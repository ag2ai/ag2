# Code Mode. Как модель узнаёт об инструментах и выбирает способ вызова

Срез на 14 декабря 2026 года. Дополнение к [обзору реализаций](code-mode-research.md) и [дизайну каналов](code-mode-channels.md). Изучены исходники, документация и тесты проектов. В AG2 отдельно проверена генерация схемы функции. Сравнительных запусков LLM не проводилось.

## Три ситуации в одном запросе

Нужно ответить на три независимых вопроса. Какие вызовы разрешены? Где модель увидит их параметры? Как она выберет способ, если разрешены оба? На первом вопросе строятся проверки хоста, на втором — представление каталога, на третьем — инструкция для модели.

| Функция в примере | Доступ | Схема функции в списке провайдера | Подсказка в описании Code Mode | Что принимает хост |
|---|---|---|---|---|
| `send_report` | Только напрямую | Полная | Отсутствует | Прямой вызов |
| `list_orders` | Только из программы | Отсутствует | Назначение, аргументы, форма результата | Вложенный вызов из разрешённой программы |
| `get_customer` | Оба | Полная | Имя метода, отсылка к прямой схеме, форма результата | Оба пути ведут к одной реализации |

### Что получит модель в предлагаемом варианте AG2

Ниже проект сообщения, не результат реального провайдера. У модели три обычные функции — `send_report`, `get_customer`, `code_mode`. Единственный параметр последней — строка `code`. В описании `code_mode` можно разместить такой текст.

```text
Use Python to combine dependent calls, loop over records, or aggregate large results.
For a single small lookup, prefer a direct call when available.
Only the functions listed here are available as tools.*. Use await and named arguments.

Code only
  tools.list_orders(*, customer_id: str, status: Literal["open", "paid"] = "paid") -> list[Order]
  List a customer's orders. Order is a dict with amount_cents: int and currency: str.

Also callable directly
  tools.get_customer(...) -> Customer
  Same named arguments as the direct get_customer tool. Customer is a dict with id: str.

Example
  customer = await tools.get_customer(email="a@example.org")
  orders = await tools.list_orders(customer_id=customer["id"])
  print(sum(o["amount_cents"] for o in orders if o["currency"] == "EUR"))
```

Пример предполагает, что прямая схема `get_customer` содержит `email`, JSON-объекты доступны как словари, а вывод через `print` поддерживается. В [согласованном дизайне](code-mode.md) программа возвращает вывод `print()` и значение последнего выражения. При такой подаче модель может сразу сгенерировать цепочку. Затем она вызывает `send_report` отдельным шагом. Если прямая схема временно скрыта или отложена, ссылка на неё бесполезна. Требуется раскрыть параметры в каталоге либо дать способ получить их до вызова.

## Что показывают первоисточники

### OpenAI Responses и Codex

[Responses API](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling) поддерживает все три режима через `allowed_callers` со значениями `direct` и `programmatic`. По умолчанию действует только прямой вызов. Приложение передаёт одну схему с `parameters` и при наличии `output_schema`. Внутренний промпт провайдера неизвестен. Для двойного доступа документация рекомендует явно указывать, когда использовать программу и когда вызывать функцию напрямую. Отложенные функции нужно найти до начала программы. [Agents SDK JS](https://github.com/openai/openai-agents-js/blob/main/packages/agents-core/src/runner/toolCaller.ts) проверяет источник вызова и отклоняет недопустимый способ.

У открытого Codex [описание exec](https://github.com/openai/codex/blob/d9658ce5b515569638b8188af654f99de1939d6a/codex-rs/code-mode-protocol/src/description.rs#L17-L33) объясняет синтаксис и поиск. [Генератор](https://github.com/openai/codex/blob/d9658ce5b515569638b8188af654f99de1939d6a/codex-rs/code-mode-protocol/src/description.rs#L398-L490) добавляет секции инструментов и пространств имён. В смешанном режиме для объявлений задан бюджет 64 000 байт. Пропущенные объявления можно запрашивать через `ALL_TOOLS`, а для отложенных предусмотрен также вариант `tools.tool_search`. В режиме поиска модель сначала выводит найденные декларации и использует их в следующей программе.

### Microsoft Agent Framework с Monty

[Провайдер](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/python/packages/monty/agent_framework_monty/_provider.py#L108-L121) перед запуском расширяет инструкции и добавляет `execute_code`. [Генератор](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/python/packages/monty/agent_framework_monty/_instructions.py#L19-L56) формирует короткую справку с типами, обязательностью, описаниями, допустимыми значениями и значениями по умолчанию. Когда компактная форма теряет ограничения, он вставляет JSON Schema. [В инструкциях](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/python/packages/monty/agent_framework_monty/_instructions.py#L86-L156) описаны `await`, именованные аргументы и параллельные вызовы. Для отдельного инструмента предусмотрена генерация его описания.

### Ещё четыре способа показать каталог

- [Docker Agent](https://docs.docker.com/ai/docker-agent/features/code-mode/) помещает в описание единого инструмента [TypeScript-декларации](https://github.com/docker/docker-agent/blob/0852a1d08d67a9d9049b20beb5d8a463bd3e79d1/pkg/tools/codemode/functions.go#L14-L36) с типами входа и результата. Часть операций остаётся только прямой.
- [Goose](https://github.com/block/goose/blob/6c4ab23bb97632e3a166c87c98bfd5fdb9c194a8/crates/goose/src/agents/platform_extensions/code_execution.rs#L244-L283) даёт отдельные `list_functions` и `get_function_details`. Сначала можно узнать имена, потом получить оригинальные входную и выходную схемы.
- [FastMCP](https://github.com/PrefectHQ/fastmcp/blob/4d3d9608a08f21a5cb8aee87182710205da9bfc6/fastmcp_slim/fastmcp/experimental/transforms/code_mode.py#L610-L663) по умолчанию сочетает поиск, получение схем и исполнение.
- [OpenClaw](https://docs.openclaw.ai/tools/code-mode/guest-api) передаёт избранные имена и краткие подсказки, для остальных предоставляет `catalog.search` и `describe()`. Если форма результата неизвестна, инструкция предлагает сначала изучить ответ или его фрагмент. Это снижает риск обращения к выдуманным полям ценой дополнительного шага.

## Pi

Pi разделяет [способ вызова инструмента](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/core/extensions/types.ts#L532-L547) и полноту его описания в запросе к модели. При активном `codemode` в обычном режиме `on` это работает так.

| `exposure` | Прямой вызов | Из JavaScript | Что видно по умолчанию |
|---|---|---|---|
| `model-only` | Пока активен | Нет | Нативная схема. Так объявлен сам `codemode` |
| `direct` | Пока активен | Пока активен | Нативная схема, для структурированного результата также подсказка о возвращаемом значении |
| `codemode` | После явной активации | Да | Имя либо пространство имён, декларации в пределах бюджета |
| `deferred` | После активации | Да | Пространство имён, если задано. Имя инструмента можно найти поиском |
| `hidden` | Нет | Нет | Ничего |

[Сессия на хосте](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/core/agent-session.ts#L1694-L1703) фильтрует доступные для вложенного вызова инструменты по `exposure`. Поэтому даже знание имени `model-only` не позволяет вызвать его через `ctx.executeTool`. У `codemode` и `deferred` доступ из кода сохраняется независимо от активации.

**Откуда модель знает аргументы.** В [интеграционном тесте](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/test/suite/agent-session-codemode.test.ts#L236-L254) инструмент `note_add` объявлен с `exposure: "codemode"`, а `note_find` с `deferred` в группе `notes`. Сокращённый фрагмент системного промпта выглядит так.

```text
<codemode>
Tools scripts can call: note_add
…
- notes: Shared notes
</codemode>
```

[Описание самого `codemode`](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/codemode/src/discovery.ts#L65-L71) объясняет, как запросить документацию. Модель может выполнить `return await api("note_add", "notes")` и получить обе сигнатуры в одном ответе. Для большой группы можно выполнить `return await api({namespace: "notes", query: "find"})`. [Результат](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/codemode/src/discovery.ts#L540-L555) содержит описание и компактную TypeScript-сигнатуру вида `tools.note_find(args: { text: string }): Promise<string>`. Если сигнатура понадобилась модели, вызов самого инструмента происходит на следующем шаге.

**Как Pi избегает повторов.** В режиме `on` параметры активных `direct` уже известны из нативной схемы, поэтому [Pi дописывает только форму результата](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/extensions/codemode/tool.ts#L203-L242), если это не обычный текст. В режиме `only` Pi убирает из запроса нативные схемы перечисленных активных `direct` и [переносит их декларации и инструкции в секцию `codemode`](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/test/suite/agent-session-codemode.test.ts#L154-L199) даже при [нулевом `inlineBudget`](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/test/suite/agent-session-codemode.test.ts#L400-L416). Это настройка представления. [Инструменты остаются активны в сессии](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/core/extensions/types.ts#L609-L618).

## Anthropic Messages API и Claude Code

В [Programmatic Tool Calling](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#the-allowed_callers-field) приложение задаёт `allowed_callers` для каждого инструмента. По умолчанию это `["direct"]`. Для вызова из Python указывают `["code_execution_20260120"]`, для обоих вариантов перечисляют оба значения. Даже при выборе только Python клиент может получить прямой `tool_use`. Если это запрещено, клиенту нужно проверять [`caller.type`](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#the-caller-field-in-responses) до выполнения.

В [примере API](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#quick-start) клиент один раз передаёт `name`, `description`, `input_schema` и `allowed_callers`. Из них сервис предоставляет [асинхронную функцию Python](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#how-programmatic-tool-calling-works), например `rows = json.loads(await query_database({"sql": sql}))`. Формат возвращаемой строки стоит описать в `description`. Точный внутренний промпт и способ устранения повторов при двух маршрутах не опубликованы. [Tool Search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool#how-tool-search-works) отдельно управляет загрузкой схем через `defer_loading`.

[Claude Code](https://code.claude.com/docs/en/code-mode#how-code-mode-works) показывает JavaScript с вызовами `$` и `edit(path, old, replacement)`. В [списке инструментов субагента](https://code.claude.com/docs/en/code-mode#use-code-mode-in-subagents) можно указать `Read, Bash, REPL`. Публичная документация описывает [правила и хуки для `REPL` и отдельных вызовов](https://code.claude.com/docs/en/code-mode#permission-checks). В ней не нашёл эквивалента `allowed_callers` для каждого инструмента, точного промпта с сигнатурами или гарантий дедупликации.

## Видимость инструментов в Python-фреймворках

| Реализация | Только напрямую | Только из кода | Оба способа для одного инструмента |
|---|---|---|---|
| Pydantic AI Harness | Не выбран селектором или помечен `model_facing` | Выбран в `CodeMode(tools=...)` и доступен | Штатный селектор разделяет наборы, режима `both` нет |
| Agno | Только в `Agent(tools=...)` | Только в `CodeMode(tools=...)` | Две отдельные регистрации, без специального флага |
| Deep Agents, langchain-quickjs | Только в списке агента | Объект `BaseTool` только в `ptc` | Инструмент агента плюс его имя в `ptc` |
| Open SWE, основной режим | Например, `slack_reply` | Большинство остальных подходящих операций, включая `create_project` при наличии доступа | Например, `fetch_url`, файловые инструменты, `search_tools` |

### Pydantic AI Harness

[В тесте с выбором только add](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/tests/harness/code_mode/test_code_mode.py#L1934-L1956) модель получает две нативные схемы, `greet` и `run_code`. Сигнатура `async def add(*, a: int, b: int) -> int` появляется в [Python-каталоге вместе с нужными TypedDict](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/code_mode/_toolset.py#L2111-L2137). Сигнатуры `greet` там нет. По умолчанию каталог идёт в инструкции, с `dynamic_catalog=False` в описание `run_code`. [После обнаружения отложенного инструмента](https://pydantic.dev/docs/ai/harness/code-mode/#tool-search-interaction) каталог пополняется. До этого вызов из программы недоступен. [Разделение наборов](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/code_mode/_toolset.py#L1516-L1535) влияет на [диспетчеризацию через callable_defs](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/code_mode/_toolset.py#L1984-L1993).

### Agno

В [примере с InventoryTools](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/cookbook/code/02_tools_in_code/basic.py#L24-L60) модель видит имя `inventory` и [подсказку вызвать help](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/code_mode.py#L137-L145). В нативном списке [регистрируются execute и по умолчанию restart](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/code_mode.py#L243-L316). Внутри ядра `help(inventory.stock_level)` показывает параметры метода, который можно сразу вызвать через `await inventory.stock_level("widget")`. [Сигнатура строится из имён и обязательности параметров](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/bridge.py#L149-L174), [типы и ограничения входят в docstring](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/bridge.py#L248-L267). Хост [проверяет пару handle и method](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/bridge.py#L975-L984) и запрещает операции с приостановкой.

### Deep Agents и Open SWE

В QuickJS [ptc принимает имена либо объекты](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/langchain_quickjs/middleware.py#L203-L242). Middleware [дополняет системный промпт](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/langchain_quickjs/middleware.py#L635-L666), сохраняя исходные схемы. Поэтому при двойной регистрации модель получает и нативную схему, и [справку в стиле TypeScript](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/langchain_quickjs/_prompt.py#L608-L683), например `tools.searchWeb(input: { query: string; limit?: number; }): Promise<string>`. **Отложенность управляет видимостью.** `deferred_tools` скрывает имя из справки и `Object.keys(tools)`, но вызов по известному имени работает. [Хост проверяет актуальную таблицу разрешённых функций](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/langchain_quickjs/_repl.py#L506-L532), поэтому сохранённая ссылка на удалённый инструмент перестаёт работать.

Open SWE поверх QuickJS [задаёт три группы](https://github.com/langchain-ai/open-swe/blob/71247a58966569b704b7ccb3ece099492baf597c/openswe/server.py#L1040-L1108) и [отфильтровывает нативные схемы](https://github.com/langchain-ai/open-swe/blob/71247a58966569b704b7ccb3ece099492baf597c/mda/rt/run_tools.py#L226-L262). [Основной граф](https://github.com/langchain-ai/open-swe/blob/71247a58966569b704b7ccb3ece099492baf597c/mda/agent.py#L210-L236) переносит справку в [обновляемое сообщение code-tools](https://github.com/langchain-ai/open-swe/blob/71247a58966569b704b7ccb3ece099492baf597c/mda/rt/run_tools.py#L780-L843). Частые операции получают полные сигнатуры, для части редких достаточно имени и строки описания, если доступен `search_tools`. Для динамического вызова [проверяются имя и разрешение текущего run_id](https://github.com/langchain-ai/open-swe/blob/71247a58966569b704b7ccb3ece099492baf597c/mda/rt/search_tools.py#L156-L178). Сам поиск пользователем не обязателен.

## TypeScript. Что видит модель и как ограничен вызов

### Vercel AI SDK — явные маршруты на каждый инструмент

В [`experimental_toolCallers`](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/content/docs/03-ai-sdk-core/18-code-mode.mdx#L81-L121) ключ задаёт целевой инструмент, значение перечисляет тех, кто может его вызвать. Для локального `codeModeTool()`, зарегистрированного под именем `code_mode`, получается такая матрица.

| Настройка инструмента | Прямая схема функции у модели | Сигнатура в каталоге `code_mode` |
|---|---|---|
| Нет записи или `[DIRECT_TOOL_CALL]` | Да | Нет |
| `['code_mode']` | Нет | Да |
| `['code_mode', DIRECT_TOOL_CALL]` | Да | Да |

SDK сначала ограничивает список активными инструментами. Функции, доступные только через локальный Code Mode, удаляются из `modelTools`. Именно по нему разбираются прямые вызовы модели. Каждый локальный исполнитель привязывается к своему словарю функций. Вызов программы проверяется по этому словарю и входной схеме. [Разделение списков](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/ai/src/generate-text/tool-caller-configuration.ts#L77-L151), [разбор прямого вызова](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/ai/src/generate-text/generate-text.ts#L1360-L1375), [вложенный вызов](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/code-mode/src/tool-invocation.ts#L55-L86).

Модель получает поле `js: string` и по умолчанию каталог в описании `code_mode`. Сокращённый пример по [тесту генератора](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/code-mode/src/tool-prompt.test.ts#L109-L128) с собственным именем и параметрами.

```ts
declare const tools: {
  "find-orders": (input: { customer: string; limit?: number; }) => Promise<{ ids: string[]; }>;
};
const result = await tools["find-orders"]({"customer":"ACME"});
return { ids: result.ids };
```

[Генератор](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/code-mode/src/tool-prompt.ts#L95-L174) использует `inputSchema`, `outputSchema`, описание и первый `inputExamples` либо синтезирует пример. Неизвестный тип становится `unknown`. В гибридном режиме входные параметры видны дважды. При `toolDiscovery: 'conversation'` каталог уходит в пользовательское сообщение. [Дедупликация](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/ai/src/generate-text/tool-caller-configuration.ts#L159-L187) сравнивает полный текст с последним строковым пользовательским сообщением и другими добавлениями этого шага. С прямыми JSON-схемами каталог не сравнивается.

### Mastra и eve — как избежать повторения входных схем

- **Mastra Core.** Два независимых списка, `Agent.tools` и `createCodeMode({tools})`, позволяют зарегистрировать функцию в любом из них или в обоих. В инструкциях появится, например, `declare function external_get_order(input: { id: string }): Promise<{ total: number }>;` для ID `get-order`. Схемы генерируются целиком, даже если доступен прямой вызов. Разные ID, совпавшие после нормализации, вызывают ошибку. Хост ищет функцию в списке конкретного исполнителя. [Регистрация](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/docs/src/content/en/docs/agents/code-mode.mdx#L74-L89), [генератор](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/packages/core/src/tools/code-mode/stub-generator.ts#L156-L211), [проверка](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/packages/core/src/tools/code-mode/code-mode.ts#L293-L321).
- **Mastra Psychoscript.** Процессор сохраняет прямые инструменты, добавляет `execute` и один [общий абзац инструкций](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/code-mode/psychoscript/src/instructions.ts#L1-L14). Имя и параметры берутся из прямой схемы. Программа вызывает `search(query)` для списка имён и описаний, `describe(name)` для типов входа и результата. [Процессор учитывает `activeTools`](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/code-mode/psychoscript/src/processor.ts#L45-L65). Для отдельного набора доступных программе функций есть [ручная регистрация](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/docs/src/content/en/docs/agents/code-mode-psychoscript.mdx#L120-L151).
- **Vercel eve.** Для обычных инструментов с `outputSchema` описание прямого инструмента дополняется типом результата `tools.<name>(input)`. При `deferred: true` поиск возвращает `{tool, description, signature}`. Отложенная загрузка управляет видимостью. Свои ограничения на вызов из программы действуют отдельно, например запрещены `endsTurn`, вложенный `workflow()` и инструменты, исполняемые провайдером. [Типы и поиск](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/docs/tools/code-mode.mdx#L81-L109), [ограничения](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/docs/tools/code-mode.mdx#L121-L130).

### Cloudflare ThinkHarness и TanStack AI — преобразование списка на каждом шаге

- **ThinkHarness.** Расширение переводит серверные инструменты в `callers: ["code"]`, исключая имена из `direct` из каталога программы. Хотя [базовый харнес допускает оба источника](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/agents/src/harness/think/extensions/types.ts#L107-L117), параметр `direct` в данном расширении оставляет инструмент вне программы. Модель получает `code({code: string})` и блок `Functions for code` с типами по пространствам имён, например `await workspace.read({path: "a.txt"})`. На каталог по умолчанию отводится около 4000 токенов. Остальное ищется через `codemode.search` и `codemode.describe`. [Параметры](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/agents/src/harness/think/extensions/codemode.ts#L40-L79), [регистрация и каталог](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/agents/src/harness/think/extensions/codemode.ts#L278-L395).
- **TanStack AI.** Выбранные плагином серверные инструменты по умолчанию доступны только через программу. `directCalls: 'keep'` сохраняет у них оба пути. Настройка общая для выбранного набора. Прочие остаются прямыми. `lazy` позволяет запросить типы через `discover_tools`. Инструменты с `needsApproval` остаются снаружи, а для части прочих плагин встраивает проверку разрешений вокруг каждого вызова. [Параметры](https://github.com/TanStack/ai/blob/a74a2340c52511d6281855548615f8dae121003d/packages/ai-code-mode/src/harness.ts#L49-L86), [отбор, проверка и итоговый список](https://github.com/TanStack/ai/blob/a74a2340c52511d6281855548615f8dae121003d/packages/ai-code-mode/src/harness.ts#L413-L490).

## Применение в AG2

### Что уже есть

- [FunctionDefinition](../../ag2/tools/final/function_tool.py#L35-L48) хранит имя, описание и параметры. Локально проверена функция `list_orders` с обязательным `customer_id: str`, полем `status: Literal["open", "paid"] = "paid"`, зависимостью через Inject, Variable, Context и возвращаемым типом `list[Order]`. Сгенерированная схема сохранила два пользовательских параметра, обязательность, enum и default. Внедряемые параметры отсутствовали. Аннотация результата в эту схему не вошла.
- [ToolSearchTool](../../ag2/tools/builtin/tool_search.py#L75-L105) помечает схемы для загрузки по запросу и регистрирует инструменты обычным способом. Это не обеспечивает ограничения «только из программы». [OpenAI Chat Completions](../../ag2/config/openai/mappers.py#L565-L570) в AG2 отклоняет такое отложенное объявление.
- [resolve_tools](../../ag2/tools/precedence.py#L37-L89) формирует зарегистрированные инструменты, видимые схемы и известные имена на текущий ход. [ADR 0020](../adr/0020-tool-name-precedence.md) объясняет, почему две регистрации одного имени в общем потоке могут дважды выполнить действие. Комбинировать два пути нужно после разрешения конфликтов. Сопоставление разных реализаций только по совпавшему имени может открыть доступ к чужой операции.

### Рекомендации исследования для первой версии

1. Пользователь явно передаёт наборы прямых и программных инструментов. При пересечении разрешены оба способа для одной реализации. Альтернатива — единый список с явными разрешениями на каждый способ, как у Vercel.
2. Собрать на ход согласованный список инструментов и разрешённых способов вызова. Из него получить прямые схемы, документацию Code Mode и таблицу функций для каждого запуска. Одну операцию регистрировать один раз. Обе точки входа проверяют способ вызова на хосте. Происхождение определяется путём диспетчеризации, поле из аргументов программы не даёт прав.
3. Для функций только из программы показать описание и полные параметры сразу. Генерировать их из схемы AG2 с учётом обязательности, вложенных объектов и допустимых значений. Если сокращение теряет ограничения, сохранить исходную схему. Для двойного доступа проверить возможность переиспользовать видимую прямую схему. Включить рекомендацию по выбору способа вызова.
4. Форму результата документировать по значению, которое действительно получит программа после преобразования на хосте. Для неизвестной формы предложить сначала вернуть небольшой образец. Аннотация исходной функции полезна, когда известен способ преобразования в JSON и он согласован с фактическим результатом.
5. Для больших каталогов отдельно оценить стоимость дополнительного хода на поиск. В первой версии с полным каталогом нельзя молча обрезать список и терять единственный способ узнать о функции.

### Проверки для реализации

| Сценарий | Критерий |
|---|---|
| Три режима в одном запросе | Снимок запроса содержит две прямые функции и Code Mode. В программе известны две функции |
| Прямое обращение к известному имени функции только для программы | Хост отклоняет его до выполнения |
| Попытка из программы обратиться к функции только для прямого вызова | Отказ даже при правильно угаданных параметрах |
| Один инструмент доступен обоими путями | Один вызов приводит к одному эффекту и одному проходу middleware |
| Изменение набора инструментов между ходами | Подсказки и фактический доступ обновляются вместе |
| Отложенная прямая схема | В каталоге нет ссылки на невидимые параметры без способа их получить |
| Сложный тип результата, отсутствующая аннотация, словарь вместо объекта | Сгенерированный пример согласован с тем, что получает программа |

Для оценки качества сравнить на одной модели три варианта показа — полные объявления, компактные ссылки на видимые схемы и поиск. Отдельно измерить выбор корректного способа, корректность аргументов и обращений к полям ответа, число ходов, токены и успешность задачи.

# Code Mode в агентных харнесах и фреймворках

Исследование от 14 декабря 2026 года для AG2. Статический анализ публичного кода и документации. Ссылки на конкретные коммиты фиксируют проверенный срез, ссылки на ветки и документацию могут измениться. Реализации из веток разработки и экспериментальных пакетов описаны без предположения о доступности в стабильных версиях. Тесты этих продуктов не запускались.

**Основной вывод.** В большинстве рассмотренных реализаций контекст инструмента остаётся в приложении. Программа модели получает функции-прокси. Когда она вызывает функцию, хост находит контекст текущего исполнения, проверяет аргументы и запускает инструмент. Особые случаи — копирование кода и состояния в удалённое ядро, передача ограниченного набора данных в VM и использование долго живущего ядра с меняющимся контекстом каждого запуска.

Под Code Mode здесь понимается возможность программы модели вызывать инструменты агента. Отдельно отмечены смежные API, у которых эту связь должен реализовать разработчик. Исполнение произвольного кода, поиск инструментов и режим редактирования файлов сами по себе этому критерию не отвечают. В публичных материалах Gemini CLI, GitHub Copilot CLI, Cursor, CrewAI и Strands я не подтвердил сопоставимый штатный механизм. Это ограничение поиска.

## Что сравнивать

| Вопрос | Где посмотреть в первую очередь | Что показывает пример |
|---|---|---|
| Как встроить вызов в ядро агента | [Pi](#pi), Pydantic AI | Единый путь вызова при раздельном учёте истории |
| Как связать отдельный процесс с живым контекстом | Codex, Mastra, Docker Agent | ID на проводе, объект запуска у диспетчера |
| Какие поля наследует вызов | Mastra, TanStack AI, Vercel AI SDK | Явный выбор полей и отдельная идентичность операции |
| Как сохранить контекст при смене потока или ячейки | Hermes, Agno, Deep Agents | Разные сроки жизни VM, задачи и полномочий |
| Как обработать паузу | eve, Mastra Psychoscript, OpenCode | Снимок VM, решения пользователя, ключ повторяемой операции |
| Как избежать обхода проверок | Deep Agents, Submilli, Cloudflare | Сравнение прямого запуска функции и штатного диспетчера |
| Когда инструмент действительно переезжает в sandbox | smolagents | Передача исходного кода и сериализованных переменных |

Далее идут [Pi](#pi), [Claude Code и Anthropic](#claude-code-messages-api-и-claude-agent-sdk), [остальные харнесы](#другие-агентные-харнесы), [Python](#python-фреймворки-и-их-расширения), [TypeScript](#фреймворки-на-typescript), [другие SDK и MCP](#другие-фреймворки-и-библиотеки) и [выводы для AG2](#выводы-для-ag2).

## Один вызов через границу исполнения

Ниже обобщённая схема для обращения к базе заказов. В варианте с локальной VM роль транспорта может играть callback. При удалённом запуске запрос и ответ сериализуются.

```mermaid
sequenceDiagram
    participant M as Модель
    participant H as Харнес
    participant S as VM программы
    participant T as Инструмент приложения
    M->>H: execute(code)
    H->>H: Привязать контекст запуска и каталог
    H->>S: Код и API прокси
    S->>H: call(7, list_orders, {status: "open"})
    H->>H: Проверить доступ, создать ID вызова
    H->>T: list_orders(status, ctx с клиентом БД)
    T-->>H: Результат
    H-->>S: result(7, разрешённые поля заказов)
    S-->>H: Агрегат по заказам
    H->>H: Закрыть канал вызовов
    H-->>M: Агрегат
```

Здесь три разных контекста. **Контекст модели** содержит историю и видимый вывод. **Состояние программы** содержит переменные и полученные данные. **Контекст инструмента** содержит зависимости, полномочия, отмену и связь с текущим вызовом. Даже если данные не попали в историю модели, их уже могла прочитать программа. Внешний провайдер VM тоже может получить их. Это важно при выборе между локальным и размещённым исполнением.

## Pi

В Pi механизм вложенных вызовов и сам Code Mode живут на разных уровнях.

* **Ядро агента** предоставляет [`runToolCall`](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/agent/src/agent-loop.ts#L804-L845). Оно подготавливает аргументы, валидирует их, запускает хуки и инструмент. Само ядро при этом не добавляет сообщения в историю и не публикует события.
* **Сессия** [создаёт свежий `ExtensionToolContext`](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/core/extensions/runner.ts#L981-L1007) для вызова. Через `ctx.executeTool(name, args)` любой инструмент может вызвать другой. Родительский ID привязан на стороне хоста, сигнал отмены наследуется по умолчанию. [AgentSession](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/core/agent-session.ts#L814-L852) передаёт в `runToolCall` текущее сообщение ассистента, историю, инструменты сессии и её хуки. [События](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/core/extensions/types.ts#L398-L425) содержат `parentToolCallId`. В результате родителя остаётся ограниченная запись `nestedCalls`, отдельные реплики для вложенных вызовов не создаются.
* **Code Mode** поставляется как [встроенное расширение CLI](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/extensions/codemode/index.ts#L1-L10). В SDK его подключают через `createCodemodeExtension()`. [QuickJS](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/docs/codemode.md#scripts) выполняет JavaScript без прямого доступа к Node.js, файловой системе и сети. [Мост на хосте](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/src/extensions/codemode/execute.ts#L561-L604) сопоставляет методы `tools.*` с разрешённым каталогом и вызывает `ctx.executeTool`. Скрипт получает результат вызова, а контекст сессии остаётся у хоста. Доступный скрипту `bash` сохраняет свои полномочия. Успешные действия до ошибки [не откатываются](https://github.com/earendil-works/pi/blob/2950b7420264c0f81581fd78f12ac5ef5bc21371/packages/coding-agent/docs/codemode.md#scripts).

## Claude Code, Messages API и Claude Agent SDK

**Claude Code** поддерживает [экспериментальный Code Mode](https://code.claude.com/docs/en/code-mode#requirements) в интерактивном терминале. По умолчанию он выключен. Публичная документация описывает поведение, внутренний формат передачи контекста неизвестен. JavaScript выполняется в сессии через `REPL`. [Правила и хуки](https://code.claude.com/docs/en/code-mode#permission-checks) можно назначить на сам `REPL` и на конкретные вложенные инструменты. В auto mode классификатор оценивает скрипт до запуска и не видит вычисленных аргументов. [Трассировка OpenTelemetry](https://code.claude.com/docs/en/code-mode#trace-calls-from-code) с версии 2.1.333 связывает вложенные вызовы с родительским `REPL`. [Песочница Bash](https://code.claude.com/docs/en/code-mode#limit-shell-commands-with-the-sandbox) охватывает команды оболочки. Сам JavaScript, файловые, сетевые и MCP-инструменты выполняются за её пределами.

**Programmatic Tool Calling в Messages API** запускает [Python в контейнере Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#how-programmatic-tool-calling-works) [без доступа в интернет](https://platform.claude.com/docs/en/agents-and-tools/tool-use/code-execution-tool#containers). При обращении к клиентскому инструменту исполнение приостанавливается. Приложение получает `tool_use`, исполняет инструмент в своём окружении и отправляет текстовый `tool_result` с ID вызова и тем же [ID контейнера](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#container-lifecycle). [`caller.tool_id`](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#the-caller-field-in-responses) связывает запрос с родительским запуском. Между вызовами остаётся обмен по API, но модель не читает промежуточные данные. [`allowed_callers`](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#the-allowed_callers-field) задаёт способ представления инструмента модели. Авторизацию должен проверять клиент. [Инструменты встроенного MCP connector](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling#tool-restrictions) в этом режиме не поддерживаются.

**Claude Agent SDK** документирует [пользовательские инструменты через MCP-сервер в процессе приложения](https://code.claude.com/docs/en/agent-sdk/custom-tools#create-a-custom-tool). В [Python SDK](https://github.com/anthropics/claude-agent-sdk-python/blob/aa3a9b6721a86d7d5391aac91042b46f6db563c6/src/claude_agent_sdk/__init__.py#L627-L648) сервер валидирует аргументы и вызывает `await tool_def.handler(arguments)`. [Хуки](https://github.com/anthropics/claude-agent-sdk-python/blob/aa3a9b6721a86d7d5391aac91042b46f6db563c6/src/claude_agent_sdk/types.py#L356-L413) отдельно получают `session_id`, `cwd`, `tool_use_id` и сведения о субагенте. Если реализовать собственный `execute_code` таким обработчиком, изоляцию кода и проверку каждого вложенного вызова нужно организовать в приложении.

## Другие агентные харнесы

### OpenAI Codex (Rust)

У публичного Codex в проверенном коммите [флаг `code_mode`](https://github.com/openai/codex/blob/d9658ce5b515569638b8188af654f99de1939d6a/codex-rs/features/src/lib.rs#L1475-L1478) ещё в разработке и по умолчанию выключен. Это статус конкретной сборки исходников. [Runtime V8](https://github.com/openai/codex/blob/d9658ce5b515569638b8188af654f99de1939d6a/codex-rs/code-mode-runtime/src/v8_init.rs) и ядро могут общаться по gRPC. [Сообщение ToolCall](https://github.com/openai/codex/blob/d9658ce5b515569638b8188af654f99de1939d6a/codex-rs/code-mode-protocol/src/grpc/codex.code_mode.v1.proto#L120-L142) несёт ID сессии, исполнения, ячейки, вызова, имя и тип инструмента, JSON-вход, порядковый номер и опциональный W3C `traceparent`. Последний нужен на каждый вызов, поскольку метаданные подписки фиксируются при открытии потока.

[Делегат ядра](https://github.com/openai/codex/blob/d9658ce5b515569638b8188af654f99de1939d6a/codex-rs/core/src/tools/code_mode/delegate.rs#L208-L329) привязывает обработчик хода к `Session`, `StepContext` и `ToolCallRuntime`. Слабая ссылка на контекст может устареть, а ячейка закрыться до отправки. [Вложенный вызов](https://github.com/openai/codex/blob/d9658ce5b515569638b8188af654f99de1939d6a/codex-rs/core/src/tools/code_mode/delegate.rs#L541-L558) получает живые объекты ядра, ID и токен отмены. Передаваемый по RPC контекст трассировки и контекст выполнения инструмента здесь принципиально разные вещи.

### Goose (Rust)

[Code Mode](https://goose-docs.ai/docs/guides/managing-tools/code-mode/) открывает поиск, описание и `execute_javascript`. В [обработчике](https://github.com/block/goose/blob/6c4ab23bb97632e3a166c87c98bfd5fdb9c194a8/crates/goose/src/agents/platform_extensions/code_execution.rs#L100-L180) Rust-замыкание хранит клон `ToolCallContext`, каталог, дочерний токен отмены и handle Tokio. Из JS приходят имя и аргументы. Хост сверяет имя с каталогом, требует объект JSON и строит `CallRequest::from(&ctx)` для `ctx.tools().call(...)`. Это пример явного переноса контекста между задачами хоста.

### OpenCode (TypeScript, ветка dev)

[Пакет @opencode/codemode](https://github.com/sst/opencode/blob/468931df671db5ab53217316d579a7320205aae0/packages/codemode/README.md) использует Psychoscript. Внутренний [ToolContext](https://github.com/sst/opencode/blob/468931df671db5ab53217316d579a7320205aae0/packages/codemode/src/codemode/tool.ts) описывает ключ операции, повтор, приостановку и идемпотентность. Отдельно [Effect-сервис](https://github.com/sst/opencode/blob/468931df671db5ab53217316d579a7320205aae0/packages/core/src/codemode/execution.ts) содержит контекст инструмента, `AbortSignal` и опциональный `runID`. Например, [fetch](https://github.com/sst/opencode/blob/468931df671db5ab53217316d579a7320205aae0/packages/core/src/codemode/fetch.ts#L49-L70) берёт оттуда данные для проверки разрешений и объединяет сигнал запуска с тайм-аутом. Наличие реализации в ветке разработки само по себе не устанавливает доступность во всех релизах.

### Hermes Agent (Python)

Особенно важен случай долгоживущего интерпретатора. У [локального ядра](https://github.com/NousResearch/hermes-agent/blob/main/tools/code_kernel.py#L279-L342) состояние Python переживает ячейку, полномочия вызова заканчиваются вместе с ней. `CellAuthority` заново захватывает `contextvars.copy_context()`, ID задачи, сессии, хода и беседы, а также thread-local обработчики подтверждения. При RPC хост выполняет `ctx.run(...)`, временно устанавливает обработчики, затем восстанавливает прежние. После `retire()` поздний запрос отклоняется. [Диспетчер](https://github.com/NousResearch/hermes-agent/blob/main/tools/code_execution_rpc.py#L26-L45) передаёт identity в `handle_function_call`. [Локальный транспорт использует сокет, удалённый может использовать файловый RPC](https://github.com/NousResearch/hermes-agent/blob/main/tools/code_execution_tool.py#L199-L209).

### OpenClaw

[Каталог строится для конкретного запуска](https://docs.openclaw.ai/tools/code-mode/configuration) после учёта агента, отправителя, канала, sandbox и политик. Часть инструментов остаётся прямой. [Каждый exec](https://docs.openclaw.ai/tools/code-mode/tool-surface) создаёт новый JS-контекст, отдельное хранилище живёт в сессии. Ожидание подтверждения приостанавливает отсчёт бюджета. [Исполнитель по умолчанию node:vm](https://docs.openclaw.ai/tools/code-mode/executors) рассчитан на доверенный код. QuickJS выбирается отдельно.

### Docker Agent (Go)

[Code Mode](https://docs.docker.com/ai/docker-agent/features/code-mode/) использует goja. [Go-замыкание](https://github.com/docker/docker-agent/blob/0852a1d08d67a9d9049b20beb5d8a463bd3e79d1/pkg/tools/codemode/exec.go#L182-L257) держит `context.Context`, runtime и tool. Хост создаёт `codemode_<uuid>` и вызывает `runner.RunTool(ctx, toolCall, tool)`, если runtime реализует `ToolRunner`. Иначе вызывается `tool.Handler` напрямую. При сравнении реализаций стоит проверять обе ветки, поскольку наличие контекста само по себе не гарантирует прохождения всех middleware.

## Python-фреймворки и их расширения

### Pydantic AI Harness — вложенный ToolManager

В [CodeMode](https://pydantic.dev/docs/ai/harness/code-mode/) модель получает `run_code` с Python-функциями. Monty исполняет программу локально или на удалённом worker. Даже в [удалённом режиме](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/docs/harness/code-mode.md#L511-L552) инструменты остаются в процессе приложения. По сети проходят вызовы и результаты. Авторизация подключения к worker задаётся отдельно от зависимостей инструментов.

1. На каждый запуск программы хост [строит вложенный ToolManager](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/code_mode/_toolset.py#L1800-L1852) с исходным `ctx`, родительским `root_capability` для хуков и набором обёрнутых инструментов. Через `partial` хост привязывает их к диспетчеру. Доступ к `ctx.deps` у инструмента остаётся локальным.
2. Хост [формирует ToolCallPart](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/code_mode/_toolset.py#L1967-L2040) с отдельным ID. [run_nested_call](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/_code_tools.py#L192-L224) проверяет входные ограничения, резервирует бюджет и вызывает штатный `handle_call`. Если запрос подтверждения или отложенный вызов не разрешён обработчиком внутри запуска, возникает ошибка. [Вложенные вызовы](https://pydantic.dev/docs/ai/harness/code-mode/#observability) видны в метаданных результата и отдельных спанах.
3. Альтернативный [IPythonCodeMode](https://pydantic.dev/docs/ai/harness/ipython-code-mode/) даёт полноценный Python с правами пользователя. [Канал stdin Jupyter](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/ipython_code_mode/_kernel.py#L77-L84) передаёт запрос с токеном ядра и JSON-ответ. На хосте [создаётся тот же тип вложенного менеджера](https://github.com/pydantic/pydantic-ai/blob/9a1f0647acb7a08f23ba6c419d85d94d7e5dacee/src/pydantic_ai_harness/pydantic_ai_harness/ipython_code_mode/_toolset.py#L308-L331).

### Agno — токен ячейки в долгоживущем ядре

[CodeMode](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/code_mode.py#L211-L228) переиспользует ядро IPython по `session_id` между запусками. Авторы [явно предупреждают](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/code_mode.py#L1-L13), что само ядро не обеспечивает изоляцию.

- Для каждой ячейки с инструментами хост [выдаёт токен и сохраняет ссылки](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/kernel.py#L599-L610) на `RunContext` и хранилище результатов. В ядре [ContextVar](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/bridge.py#L99-L137) копируется при создании asyncio-задачи. Запрос через Jupyter comm содержит `id, handle, method, kwargs, token`. Ответ идёт по control-каналу, пока shell занят ячейкой.
- [Хост ищет токен](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/bridge.py#L974-L1013), присваивает `prepared._run_context` и запускает `FunctionCall`. Фоновая задача сохраняет исходный контекст, пока токен входит в [окно из восьми записей](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/kernel.py#L54). При промахе используется текущий контекст сессии, в крайнем случае создаётся новый. Для изоляции пользователей полагаться на такой токен нельзя.
- [Хуки самого инструмента работают](https://github.com/agno-agi/agno/blob/106219204a35f4e77fb1e6ac60fbf9e5083aa43a/libs/agno/agno/tools/code/bridge.py#L1-L32), агентские хуки оборачивают ячейку целиком. Инструменты с подтверждением, внешним выполнением или ожиданием пользователя запрещены внутри ячейки.

### LangGraph, LangChain, Deep Agents и Open SWE

- **[langgraph-codeact](https://github.com/langchain-ai/langgraph-codeact/blob/de14f16f5eb96351086c675c6a1bca238974b57d/langgraph_codeact/__init__.py#L56-L118)** — отдельная реализация LangChain. Граф передаёт в пользовательскую `eval_fn` текст программы и словарь из предыдущих переменных и `tool.name → tool.func`. Новые переменные возвращаются в состояние графа. Транспорт функций в удалённую среду и внедрение зависимостей остаются задачей исполнителя.
- **[langchain-quickjs](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/README.md#L230-L275)** — пакет в репозитории Deep Agents. `CodeInterpreterMiddleware(ptc=[...])` регистрирует JS-интерфейс `tools.*` в QuickJS. [Обработчик на хосте](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/langchain_quickjs/_repl.py#L530-L552) выделяет ID, [создаёт производный ToolRuntime](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/langchain_quickjs/_ptc.py#L278-L343) с актуальным state и родительскими context, config, store, stream_writer, инъецирует аргументы и вызывает инструмент на исходном event loop. Обновления из `Command.update`, кроме messages, видны следующим вызовам. **Обычный ToolNode обходится**, поэтому [interrupt_on не применяется к каждой операции](https://github.com/langchain-ai/deepagents/blob/a7c03ab093dc794535d762c84cec6e16c8cc834c/libs/partners/quickjs/langchain_quickjs/middleware.py#L218-L224).
- **Open SWE** использует [свою копию интеграции с QuickJS](https://github.com/langchain-ai/open-swe/tree/71247a58966569b704b7ccb3ece099492baf597c/vendor/langchain-quickjs). [Политика агента](https://github.com/langchain-ai/open-swe/blob/71247a58966569b704b7ccb3ece099492baf597c/openswe/server.py#L1040-L1112) отдельно определяет, что вызывать напрямую, из кода и обоими способами.
- **[Submilli](https://github.com/submilli/submilli-python/blob/d087be258e545533afdbf3a82847a8ae35c85696/packages/langchain-submilli/README.md#L96-L116)** — внешняя Python-интеграция для запуска TypeScript. Сервер приостанавливает программу, [адаптер](https://github.com/submilli/submilli-python/blob/d087be258e545533afdbf3a82847a8ae35c85696/packages/langchain-submilli/src/langchain_submilli/_app_tools.py#L263-L361) исполняет вызов через `ToolNode` со state, context и store запуска. Для подтверждений предусмотрена [явная обработка interrupt](https://github.com/submilli/submilli-python/blob/d087be258e545533afdbf3a82847a8ae35c85696/packages/langchain-submilli/src/langchain_submilli/_app_tools.py#L127-L198). У проекта также есть [адаптер OpenAI Agents SDK](https://github.com/submilli/submilli-python/blob/d087be258e545533afdbf3a82847a8ae35c85696/packages/openai-agents-submilli/README.md#L144-L181).
- **[Bog Agents](https://github.com/bogware/bog-agents/blob/ecccb74f651a7f0936dffbaa8fddaf0aa0239a77/libs/bog-agents/bog_agents/middleware/code_mode.py#L251-L377)** — `CodeModeMiddleware` запускает дочерний Python. Родитель формирует запрос с копией state, исходным runtime и ID, применяет обёртки, запрещает инструменты с подтверждением. При отсутствии системной песочницы возможен запуск без изоляции.

### Google ADK — отдельное расширение

В стандартном [BaseCodeExecutor](https://github.com/google/adk-python/blob/92eb09709dc1eb0259a6ec8a1bcc4451dd6a1db8/src/google/adk/code_executors/base_code_executor.py#L82-L96) исполнитель получает `InvocationContext` рядом с [CodeExecutionInput](https://github.com/google/adk-python/blob/92eb09709dc1eb0259a6ec8a1bcc4451dd6a1db8/src/google/adk/code_executors/code_execution_utils.py#L50-L64) (код, файлы, execution_id). Этот контракт сам по себе не публикует инструменты для программы.

Сторонний [A2ANet/adk-code-mode](https://github.com/A2ANet/adk-code-mode/blob/e08beb5e045f19ce936746dfadd52e7de21ac487/README.md#L305-L318) даёт контейнеру пакет `tools` с прокси, протокол JSON Lines и удалённый канал WebSocket. [ExecuteCodeTool](https://github.com/A2ANet/adk-code-mode/blob/e08beb5e045f19ce936746dfadd52e7de21ac487/src/adk_code_mode/tool.py#L405-L450) извлекает исходный `InvocationContext`. [Диспетчер](https://github.com/A2ANet/adk-code-mode/blob/e08beb5e045f19ce936746dfadd52e7de21ac487/src/adk_code_mode/tools/dispatcher.py#L147-L155) создаёт локальный `ToolContext` с этим контекстом и отдельным `function_call_id`. Он [воспроизводит цепочку](https://github.com/A2ANet/adk-code-mode/blob/e08beb5e045f19ce936746dfadd52e7de21ac487/src/adk_code_mode/tools/dispatcher.py#L259-L311) плагинов и обработчиков до, после и при ошибке `tool.run_async`. При изменении ADK эту копию логики нужно сверять с основным исполнителем.

### OpenAI Agents SDK — два интерфейса

В [Responses API](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling) JavaScript исполняется на стороне сервиса. Для клиентской функции приложение получает `function_call` с собственным `call_id` и ссылкой `caller.caller_id` на программу. Возвращая результат, клиент сохраняет `call_id` и `caller` для продолжения нужной программы.

В [Python SDK](https://openai.github.io/openai-agents-python/tools/#programmatic-tool-calling) доступ включают через `ProgrammaticToolCallingTool` и `allowed_callers`. Для Python-функции [Runner](https://github.com/openai/openai-agents-python/blob/b02eb7ba3dc42bb628a4bc13a52910ff9f62d706/src/agents/run_internal/tool_execution.py#L1875-L1889) строит [ToolContext.from_agent_context](https://github.com/openai/openai-agents-python/blob/b02eb7ba3dc42bb628a4bc13a52910ff9f62d706/src/agents/tool_context.py#L199-L245) из локального `RunContextWrapper` и метаданных вызова. Сохраняются штатные проверки, хуки, лимиты и приостановка на подтверждение через `RunState`. Отдельно в [v1 alpha с Codex](https://openai.github.io/openai-agents-python/beta/v1/ref/codex/agent/) есть `tool_mode` и лимит конкурентности Python-функций на поток агента.

## Фреймворки на TypeScript

### Mastra — два разных контракта контекста

**Базовый `createCodeMode`.** В стандартном транспорте вызов `external_*` записывает в stdout строку JSON с полями `{type: "rpc", id, tool, args}`. Хост вызывает `dispatch(tool, args)` и пишет в stdin ответ `{type: "rpc-result", id, ok, result, error}`. Идентификатор связывает ответ с ожидающим Promise. В этом протоколе нет поля для контекста. [Код программы](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/packages/core/src/tools/code-mode/runner.ts#L98-L132) и [транспорт](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/packages/core/src/tools/code-mode/transport.ts#L131-L160).

- На хосте `dispatch` замыкает внешний `ctx`. Вложенный инструмент получает `mastra`, `requestContext`, `workspace` и сигнал отмены конкретного запуска. Если есть внешний агент, наследуются `agentId`, `threadId`, `resourceId` и `runId`, а `toolCallId` генерируется заново. История пуста, родительские stream и resume state исключены, вложенный `suspend()` выбрасывает ошибку. [Формирование контекста](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/packages/core/src/tools/code-mode/code-mode.ts#L248-L328).
- Транспорт определяет степень изоляции. Среди вариантов есть E2B, V8 isolate и QuickJS-WASM. Явно выбранный `LocalSandbox` исполняет программу с правами хоста. [Выбор окружения](https://mastra.ai/docs/agents/code-mode#remote-sandboxes) и [проверка конфигурации](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/packages/core/src/tools/code-mode/code-mode.ts#L228-L246).

**`@mastra/psychoscript` (beta).** В режиме worker инструмент остаётся в главном потоке. Worker посылает `start(key, tool, input)`, `wait` и `cancel`. Хост собирает параметры вызова из своей сессии, включая сообщения, `requestContext`, `workspace`, `actor`, `mcp`, `tracingContext`, сигнал отмены и обёртку над выводом. По ключу `<outer tool call id>:<n>` восстанавливаются данные паузы именно этого вызова. Для продолжения после перезапуска нужен постоянный кэш контрольных точек. [Протокол worker](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/code-mode/psychoscript/src/runner/worker.ts#L25-L55), [вложенный вызов](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/code-mode/psychoscript/src/session.ts#L396-L441), [сохранение и восстановление](https://github.com/mastra-ai/mastra/blob/522f735b22c22fea91f7ad69810e5ced4c84d6be/docs/src/content/en/docs/agents/code-mode-psychoscript.mdx#L187-L219).

### Vercel eve — как сохранить прогресс при ожидании человека

[Опциональный `workflow({ mode: "execute", tools: true })`](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/docs/tools/code-mode.mdx#L18-L42) запускает JavaScript в QuickJS-WASM. Видимый программе объект `ctx` содержит только метод `agent`. Он и `tools.<name>(input)` идут через один мост `__bridge("call", {name, input})`. Для поиска предусмотрен отдельный канал. [Определение прокси](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/packages/eve/src/execution/code-mode/program-step.ts#L90-L94) и [JSON-сериализация](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/packages/eve/src/execution/code-mode/sandbox.ts#L78-L85).

Хост вызывает `executeToolCall`, подставляя `runtime.ctx`, историю сессии, `abortSignal`, запомненные решения по разрешениям, публикацию событий и телеметрию. У каждого вложенного вызова своя проверка прав. Запросы подтверждения из `Promise.all` могут объединиться в один диалог. [Параметры на хосте](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/packages/eve/src/execution/code-mode/program-step.ts#L208-L232) и [политика разрешений](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/docs/tools/code-mode.mdx#L148-L156).

При ожидании подтверждения или OAuth сохраняется состояние VM. Если процесс упал до сохранения, при повторе завершённые вызовы получают ранее записанные результаты. Начатый вызов без записанного результата выдаёт перехватываемый `ToolError`, поскольку внешний эффект уже мог произойти. Ещё не начатые вызовы получают детерминированные ID `<programCallId>/<index>`. [Правила восстановления и трассировки](https://github.com/vercel/eve/blob/da027d3ee52b1ac029831f445722a345792f5bc9/docs/tools/code-mode.mdx#L158-L172).

### Vercel AI SDK — отдельный пакет с локальным исполнением

Экспериментальный [`@ai-sdk/code-mode`](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/content/docs/03-ai-sdk-core/18-code-mode.mdx#L7-L22) создаёт новый контекст QuickJS. Обёртка передаёт `executionOptions` хостовой функции `runCodeMode`. При вызове инструмента хост берёт оттуда `messages`, `context` и совместимый `experimental_context`. Сигнал отмены берётся у выполняющегося запроса. Для вложенного вызова создаётся ID `<outerToolCallId>:tool-<requestIndex>`. Хост декодирует и валидирует JSON, подставляет этот ID в параметры и проверяет необходимость подтверждения. [Привязка инструментов](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/code-mode/src/code-mode-tool.ts#L48-L80), [сборка контекста](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/code-mode/src/run-code-mode.ts#L271-L328), [валидация и подтверждение](https://github.com/vercel/ai/blob/ab44cc3a1db074229f71958d90252bceaa58c18f/packages/code-mode/src/tool-invocation.ts#L68-L119).

### Cloudflare Agents SDK — два способа привязать инструмент

В `DynamicWorkerExecutor` дочерний Worker получает по Workers RPC ссылку на `ToolDispatcher`. Его метод `call(name, argsJson)` ищет функцию в таблице хоста, декодирует аргументы и возвращает закодированный результат или ошибку. Отдельные коннекторы могут работать через прямой RPC. [Диспетчер](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/codemode/src/executor.ts#L230-L259) и [коннекторы](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/codemode/src/executor.ts#L465-L476).

- В простом [адаптере `createCodeTool`](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/codemode/src/tool.ts#L27-L57) путь с проверкой схемы вызывает `execute(result.value)`. Второй аргумент с опциями внешнего вызова AI SDK автоматически не подставляется. Зависимости можно привязать в замыкании на стороне приложения.
- В экспериментальном [расширении ThinkHarness](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/agents/src/harness/think/extensions/codemode.ts#L250-L260) хостовые функции захватывают `callOptions.invoke` текущего вызова. Каждая вызывает `invoke(fn.tool, args)`, сохраняя регистрацию шага, хуки и подтверждения харнеса. Поиск по каталогу обрабатывается отдельно. [Реализация](https://github.com/cloudflare/agents/blob/4d40001ad511419974e28b040f2b36bc5c5dda41/packages/agents/src/harness/think/extensions/codemode.ts#L326-L380).

### TanStack AI — явный список наследуемых полей

[`@tanstack/ai-code-mode`](https://github.com/TanStack/ai/blob/a74a2340c52511d6281855548615f8dae121003d/docs/code-mode/code-mode.md#L120-L130) запускает `execute_typescript` в отдельном окружении. Для каждого `external_*` хост использует заранее собранный объект с `context`, `abortSignal`, `threadId` и `emitCustomEvent`. Поля родительского вызова `toolCallId` и `inputResponse` исключены. Обёртка публикует события вызова и результата. Базовые фабрики отвергают инструменты с `needsApproval: true`, для них документация рекомендует прямой вызов. [Построение и вызов функций](https://github.com/TanStack/ai/blob/a74a2340c52511d6281855548615f8dae121003d/packages/ai-code-mode/src/bindings/tool-to-binding.ts#L114-L177).

### OpenAI Agents SDK for JavaScript — среда у провайдера

[`programmaticToolCallingTool()`](https://github.com/openai/openai-agents-js/blob/main/docs/src/content/docs/guides/tools.mdx#L361-L395) использует размещённый у провайдера JavaScript в Responses API. Через `allowedCallers` приложение разрешает прямой вызов, программный или оба. По умолчанию разрешён только прямой. Для функций приложения SDK проверяет источник вызова, связывает программу с вызовом через `callerId` и локально вызывает `options.execute(parsed, runContext, details)`. Результат такого инструмента передаётся провайдеру. [Проверка источника](https://github.com/openai/openai-agents-js/blob/main/packages/agents-core/src/runner/toolCaller.ts), [связь с программой](https://github.com/openai/openai-agents-js/blob/main/packages/agents-core/src/toolInvocation.ts#L206-L214), [исполнение](https://github.com/openai/openai-agents-js/blob/main/packages/agents-core/src/tool.ts#L2466), [пример](https://github.com/openai/openai-agents-js/blob/main/examples/tools/programmatic-tool-calling.ts).

## Другие фреймворки и библиотеки

### Microsoft Agent Framework (Python и .NET)

В [Python-варианте с Monty](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/python/packages/monty/agent_framework_monty/_monty_bridge.py#L282-L385) VM приостанавливается на внешней функции. Хост запоминает имя и kwargs по `call_id`, исполняет ожидаемые операции через `asyncio.gather` и возобновляет VM с результатами. [Callback](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/python/packages/monty/agent_framework_monty/_execute_code_tool.py#L190-L201) привязан к `FunctionTool.invoke(skip_parsing=True)`, чтобы вернуть значение до упаковки в Content. [Stub исключает внедряемый контекст](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/python/packages/monty/agent_framework_monty/_monty_bridge.py#L113-L130). Важная деталь для аудита — [если хотя бы один инструмент требует подтверждения, оно поднимается на execute_code](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/python/packages/monty/agent_framework_monty/_execute_code_tool.py#L105-L117). Это другая гранулярность, чем проверка фактических аргументов каждого дочернего вызова.

В [.NET LocalCodeAct](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/dotnet/src/Microsoft.Agents.AI.LocalCodeAct/Internal/ProcessBridge.cs#L229-L276) хост разбирает сообщение от процесса Python, создаёт свежие `AIFunctionArguments` и вызывает `tool.InvokeAsync(arguments, cancellationToken)`. В этом месте видно наследование отмены, но нет автоматического копирования всех параметров внешнего вызова. Есть также [вариант Hyperlight](https://github.com/microsoft/agent-framework/blob/672f710be5f58a7c9437a352a0d39b7b26effbef/docs/features/code_act/dotnet-implementation.md).

### DSPy RLM и LlamaIndex CodeActAgent

[DSPy RLM](https://github.com/stanfordnlp/dspy/blob/main/dspy/predict/rlm.py#L860-L880) регистрирует функции в интерпретаторе. Стандартный [PythonInterpreter](https://github.com/stanfordnlp/dspy/blob/main/dspy/primitives/python_interpreter.py#L550-L619) обрабатывает запросы из Deno/Pyodide в Python через `self.tools[tool_name](**kwargs)`. Приложение может привязать зависимости при создании callable. Из этого кода не следует наличие отдельного контекста дочернего вызова.

[LlamaIndex CodeActAgent](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/agent/workflow/codeact_agent.py#L70-L150) требует пользовательский `code_execute_fn`, извлекает `real_fn` для описаний и явно отклоняет `FunctionTool.requires_context`. Это пример ограничения API. Нужные зависимости и способ доступа к функциям определяет автор исполнителя.

### Hugging Face smolagents

Полезный контрпример. [CodeAgent](https://github.com/huggingface/smolagents/blob/4da0286e2c8a13e713f0d602d7070738abf765e7/src/smolagents/agents.py#L485-L495) передаёт переменные состояния и инструменты исполнителю. [Базовый RemotePythonExecutor](https://github.com/huggingface/smolagents/blob/4da0286e2c8a13e713f0d602d7070738abf765e7/src/smolagents/remote_executors.py#L94-L132) устанавливает пакеты, генерирует Python-определения инструментов и выполняет их в удалённом ядре. Состояние передаётся через `SafeSerializer`, с возможностью разрешить pickle, и попадает в пространство имён программы. Это копирование данных и кода. Открытая транзакция, соединение с БД и Python-объекты хоста с идентичностью в памяти автоматически через такую границу не переносятся.

### Инструменты уровня MCP

- **FastMCP**. В экспериментальном [серверном transform](https://github.com/PrefectHQ/fastmcp/blob/4d3d9608a08f21a5cb8aee87182710205da9bfc6/fastmcp_slim/fastmcp/experimental/transforms/code_mode.py#L764-L816) Monty получает внешнюю функцию `call_tool`. Она захватывает MCP Context, повторно получает каталог для него и вызывает `ctx.fastmcp.call_tool`. Ограничены число вызовов при заданном лимите и общее время, включая ожидание хоста. В [клиентском варианте](https://github.com/PrefectHQ/fastmcp/blob/4d3d9608a08f21a5cb8aee87182710205da9bfc6/fastmcp_slim/fastmcp/experimental/client/code_mode.py#L220-L247) замыкание использует уже созданный MCP-клиент. Это две разные точки интеграции с разным доступом к данным приложения.
- **[rmcp-codemode (Rust)](https://docs.rs/rmcp-codemode/latest/rmcp_codemode/)**. `CodeExecutor → ToolInvoker → ServerHandler` поверх MCP. Стандартный QuickJS работает в процессе, исполнитель заменяем.
- **[UTCP Code Mode](https://github.com/universal-tool-calling-protocol/code-mode)** предоставляет клиент TypeScript для инструментов UTCP и MCP. **[Cloudflare MCP](https://blog.cloudflare.com/code-mode-mcp)** представляет целый API через поиск и выполнение. Это способы подключить программный доступ независимо от харнеса. Контекст сервера или клиента сам по себе не даёт доступ к объектам DI агента.

## Выводы для AG2

Это предложения для прототипа по [срезу AG2](https://github.com/ag2ai/ag2/tree/3f3679a66b530e68956c6ea51f4e78b00623d39d). Принятые позднее решения собраны в [описании Code Mode](code-mode.md).

### Точка интеграции

[ConversationContext](../../ag2/context.py#L141-L158) содержит stream, variables и dependencies. [FunctionTool.register](../../ag2/tools/final/function_tool.py#L130-L168) при регистрации оборачивает вызов в middleware и подписывает его на события по имени инструмента. При исполнении `guarded_call` получает `replace(context, tool_call_id=event.id)` и текущий dependency provider. Это уже почти нужная семантика для вложенной операции. Прямой вызов Python-функции пропустил бы часть этого пути.

В [ToolExecutor](../../ag2/tools/executor.py#L60-L157) пакетный вызов завершает этап инструментов. Публикация `ToolResultsEvent` запускает следующий запрос к модели. Внутренний [путь одиночного вызова](../../ag2/tools/executor.py#L180-L203) подписывается на исход с нужным ID до отправки `ToolCallEvent`. Он различает результат, ошибку и передачу исполнения клиенту. При сбое запроса человеку `HumanInputError` выходит наружу. [Восстановление истории](../../ag2/history.py#L280-L320) тоже различает единичные и пакетные результаты.

**Предлагаемый прототип** объединяет подход Pi к вложенным вызовам, Pydantic AI к ограниченному набору инструментов и Hermes к сроку жизни полномочий.

1. На время `execute` связать с каналом конкретный контекст AG2, ID родителя, доступные инструменты, бюджет и отмену. В первом варианте достаточно отдельного callback на одно выполнение. При общем RPC-соединении хосту нужна проверяемая привязка запроса к исполнению. Переданный программой ID предназначен для сопоставления ответов.
2. Передать VM сигнатуры и прокси. Запрос от программы содержит имя и аргументы. Хост проверяет доступ по каталогу именно этого запуска, назначает собственный ID и вызывает зарегистрированный инструмент. Клиент БД, tenant, stream и провайдер DI остаются на хосте. Если программе нужны данные пользователя, их можно явно открыть через узкую функцию.
3. Выделить общий путь одиночного вызова и проверить его с отдельным набором зарегистрированных инструментов. Скрытие схемы от LLM само по себе не блокирует вызов по имени в общем stream. Проверить совпадающие имена, повторную регистрацию middleware, рекурсию и попытку вызвать инструмент вне каталога.
4. Вернуть VM сериализуемое значение либо контролируемую ошибку. Для трассировки сохранить связь `родитель → дочерний вызов → исход`. В историю для модели должен попасть только итог внешнего вызова. Сырые результаты в логах и наблюдателях требуют отдельной политики доступа.
5. Сначала поддержать функции, которые завершаются на хосте. Обычное ожидание человека внутри живой корутины и возобновление после завершения процесса — две разные задачи. Для `ClientToolHandoff` и долгой паузы нужны сохранение программы, восстановление ожидающих вызовов и защита от повторных побочных эффектов.
6. При отмене закрыть приём новых запросов и дождаться завершения отменяемых операций. [Текущий исполнитель](../../ag2/tools/executor.py#L65-L89) отдельно отмечает ограничение синхронных функций в рабочих потоках. Уже выполненные изменения не откатятся автоматически.

### Что проверить до выбора API

| Проверка | Ожидаемый результат |
|---|---|
| Два одновременных запуска одного агента с разными зависимостями и одинаковыми именами инструментов | Каждый инструмент получает свой объект клиента через Inject и свои Variable |
| Два вызова внутри одной программы | Разные tool_call_id, общий родитель, изменения переменных следуют явно выбранным правилам |
| Параллельные операции с ответами в обратном порядке | Ответ получает ожидающая его функция, лимит учитывает каждый вызов |
| Middleware меняет аргументы или отклоняет операцию | Проверяются фактические аргументы, отклонённое действие не выполняется |
| Большой результат содержит уникальную строку, программа возвращает только длину | Строки нет в следующем запросе провайдеру и в восстановленной истории |
| Сбой HITL, отмена, поздний callback после старта другой ячейки | Нет ложного успешного ответа, у старого кода нет доступа к новому контексту |
| Повтор после сбоя между записью и ответом | Система различает подтверждённое завершение и неизвестный исход, не повторяет запись вслепую |

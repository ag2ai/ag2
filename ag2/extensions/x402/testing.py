# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Collection


class FakeFacilitator:
    def __init__(self, valid_payments: Collection[str]) -> None:
        self.valid_payments = valid_payments  # payments it will accept
        self.settled: list[str] = []  # payments it has taken money for

    def verify(self, payment: str) -> bool:
        return payment in self.valid_payments

    def settle(self, payment: str) -> bool:
        self.settled.append(payment)
        return True

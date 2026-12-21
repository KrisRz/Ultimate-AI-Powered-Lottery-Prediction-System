"""Two report-only readings beside the verdict.

1. A special Must-Be-Won at the sales two-round specials have actually drawn.
   The Wednesday constant (x2.21) is four single-round Christmas draws; the
   scorecard shows the three specials since June selling 75-90% of the
   forecast. The draw of 2026-12-23 is SKIP at the installed constant and
   break-even to +GBP 0.25 a line across those readings - worth showing, and
   not enough to change the advice.
2. How one line's return is distributed, from `line_return_distribution`.

The scorecard here is a literal snapshot (data/mbw_validation.csv through
draw 3234), not the collected file.
"""

from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from lottery.ev import (
    DrawConditions,
    at_measured_special_sales,
    classify,
    expected_cowinner_share,
    line_return_distribution,
    line_return_summary,
    should_play,
    special_sales_ratios,
)
from scripts import ev_play
from scripts.monitoring import ev_alert

SCORECARD = pd.DataFrame(
    [(3196, "2026-08-08", 9_459_223, 11_741_204, "cap-driven"),
     (3205, "2026-09-09", 5_918_273, 7_399_061, "cap-driven"),
     (3206, "2026-09-12", 10_528_669, 11_747_134, "special-event"),
     (3214, "2026-10-10", 8_779_629, 11_747_134, "special-event"),
     (3226, "2026-11-21", 9_946_649, 11_422_395, "special-event"),
     (3234, "2026-12-19", 9_802_988, 10_436_289, "cap-driven")],
    columns=["draw_number", "draw_date", "measured_lines", "predicted_lines", "kind"])

# The draw of Wednesday 2026-12-23 as the advisor priced it on 2026-12-21.
WEDNESDAY_SPECIAL = DrawConditions(
    jackpot=12_000_000, roll_down=True, special_event=True,
    tickets_sold=10_769_844, draw_date=date(2026, 12, 23))


class TestSpecialSalesRatios:
    def test_only_specials_and_in_draw_order(self):
        ratios = special_sales_ratios(SCORECARD)
        assert [d for d, _, _ in ratios] == [3206, 3214, 3226]
        assert [day for _, day, _ in ratios] == [5, 5, 5]          # all Saturdays
        assert [round(r, 3) for _, _, r in ratios] == [0.896, 0.747, 0.871]

    def test_single_round_specials_are_not_the_new_game(self):
        old = pd.DataFrame([(3131, "2025-12-24", 9_000_000, 10_000_000, "special-event")],
                           columns=SCORECARD.columns)
        assert special_sales_ratios(old) == []

    def test_nothing_scored_is_an_empty_answer(self):
        assert special_sales_ratios(None) == []
        assert special_sales_ratios(SCORECARD.iloc[0:0]) == []


class TestAtMeasuredSpecialSales:
    def test_reprices_at_the_highest_and_the_lowest_ratio(self):
        sm = at_measured_special_sales(WEDNESDAY_SPECIAL, SCORECARD)
        low, high = sm["least_favourable"], sm["most_favourable"]
        assert low["cond"].tickets_sold == int(10_769_844 * 10_528_669 / 11_747_134)
        assert high["cond"].tickets_sold == int(10_769_844 * 8_779_629 / 11_747_134)
        # fewer lines sold, more EV - and both above the installed verdict
        installed = should_play(WEDNESDAY_SPECIAL)["ev_best_line"]
        assert installed < low["verdict"]["ev_best_line"] < high["verdict"]["ev_best_line"]
        assert sm["n"] == 3 and sm["draws"] == [3206, 3214, 3226]

    def test_it_says_no_reading_is_on_this_weekday(self):
        assert at_measured_special_sales(WEDNESDAY_SPECIAL, SCORECARD)["same_weekday"] == 0
        saturday = replace(WEDNESDAY_SPECIAL, draw_date=date(2026, 12, 26))
        assert at_measured_special_sales(saturday, SCORECARD)["same_weekday"] == 3

    def test_it_never_moves_the_advice(self):
        """The low end clears the threshold on this draw. The advice is still
        SKIP: `classify` is not given this reading, by design."""
        verdict = should_play(WEDNESDAY_SPECIAL)
        sm = at_measured_special_sales(WEDNESDAY_SPECIAL, SCORECARD)
        assert sm["most_favourable"]["verdict"]["play"]
        assert not verdict["play"]
        assert classify(verdict, None) == "SKIP"

    @pytest.mark.parametrize("cond", [
        replace(WEDNESDAY_SPECIAL, special_event=False),              # a capped roll
        replace(WEDNESDAY_SPECIAL, roll_down=False, special_event=False),
    ])
    def test_does_not_apply_to_other_draws(self, cond):
        assert at_measured_special_sales(cond, SCORECARD) is None

    def test_nothing_scored_yet(self):
        assert at_measured_special_sales(WEDNESDAY_SPECIAL, None) is None


class TestReturnSummary:
    LINE = (32, 33, 37, 41, 43, 54)

    def test_matches_the_exact_distribution(self):
        dist = line_return_distribution(self.LINE, WEDNESDAY_SPECIAL)
        summary = line_return_summary(self.LINE, WEDNESDAY_SPECIAL)
        assert summary["p_any_prize"] == pytest.approx(
            sum(p for x, p in dist if x > 0))
        assert summary["expected_return"] == pytest.approx(sum(x * p for x, p in dist))
        assert 0 < summary["p_profit"] < summary["p_any_prize"] < 1
        assert 0 < summary["top_prize_share"] < 1

    def test_two_rounds_pay_something_about_one_line_in_five(self):
        summary = line_return_summary(self.LINE, WEDNESDAY_SPECIAL)
        assert 1 / summary["p_any_prize"] == pytest.approx(4.9, abs=0.1)

    def test_a_small_shared_jackpot_still_counts_as_a_top_prize(self):
        """A pool that pays this line less than Match 5 + Bonus is still the
        jackpot; a threshold on the undivided pool left it out."""
        small = DrawConditions(jackpot=1_050_000, tickets_sold=40_000_000)
        share = small.jackpot * expected_cowinner_share(
            self.LINE, small.tickets_sold, small.rounds)
        assert share < small.prizes.match_5_bonus          # the case in question
        dist = line_return_distribution(self.LINE, small)
        expected = sum(x * p for x, p in dist)

        def carried_by(threshold):
            return sum(x * p for x, p in dist if x >= threshold) / expected

        got = line_return_summary(self.LINE, small)["top_prize_share"]
        assert got == pytest.approx(carried_by(share))
        # the undivided pool as the threshold drops every jackpot outcome
        assert got > carried_by(min(small.prizes.match_5_bonus, small.jackpot))

    def test_an_ordinary_draw_leans_harder_on_the_jackpot(self):
        ordinary = DrawConditions(jackpot=12_000_000, tickets_sold=8_000_000)
        assert (line_return_summary(self.LINE, ordinary)["top_prize_share"]
                > line_return_summary(self.LINE, WEDNESDAY_SPECIAL)["top_prize_share"])


class TestWhereTheyAreShown:
    def _readings(self):
        return (at_measured_special_sales(WEDNESDAY_SPECIAL, SCORECARD),
                line_return_summary(should_play(WEDNESDAY_SPECIAL)["reference_line"],
                                    WEDNESDAY_SPECIAL))

    def test_printout_lines_name_the_caveats(self):
        sm, _ = self._readings()
        text = "\n".join(ev_play.special_sales_lines(sm))
        assert "Two-round specials:" in text
        assert "x0.75-x0.90" in text and "the 3 specials since June" in text
        assert "none on a Wednesday yet" in text
        assert "not part of the verdict" in text
        assert ev_play.special_sales_lines(None) == []
        assert ev_play.return_lines(None, WEDNESDAY_SPECIAL) == []

    def test_budget_mail_carries_both_and_keeps_its_subject(self):
        sm, returns = self._readings()
        verdict = should_play(WEDNESDAY_SPECIAL)
        plain = ev_alert.build_budget_mail(WEDNESDAY_SPECIAL, verdict, date(2026, 12, 23))
        subject, body = ev_alert.build_budget_mail(
            WEDNESDAY_SPECIAL, verdict, date(2026, 12, 23),
            special_measured=sm, returns=returns)
        assert subject == plain[0] and "still -EV" in subject
        assert "The model says SKIP" in body
        assert "Two-round specials:" in body and "One line:" in body
        assert "Two-round specials:" not in plain[1]

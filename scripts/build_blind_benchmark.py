#!python3
"""Construct and Physically Verify the 112-Task Pre-Registered Blind Benchmark on PostgreSQL 16.

Zero LLM calls are made in this script: it constructs the 96 valid analytical tasks (F1..F7:
80 genuine PG16 `statement_timeout` recovery tasks + 16 fast-path false-block negative controls)
plus 16 under-specified/ambiguous boundary tasks (F8) across 3 unseen public domains (`airlines`,
`delivery`, `traffic` — 3,815,081 rows total, ZERO overlap with `Olist` dev set), boots the
air-gapped PostgreSQL 16 cluster, verifies every initial SQL timeout and gold SQL execution across
all 4 counterfactual instances (`D0, D1, D2, D3`), and writes `blind_benchmark_112.json` +
`FROZEN_BLIND_PROTOCOL_RECEIPT.json` (SHA-256 pre-registration receipt).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pg16_blind_env import IsolatedPG16Cluster

PG_TIMEOUT_MS = 700


def generate_candidate_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # =========================================================================
    # FAMILY F1 (14 tasks, `airlines`): Non-SARGable Temporal + Multi-Leg Ticket/Flight Counts
    # =========================================================================
    f1_specs = [
        ("air_f1_01", "Business", "DME", "July 2017", "2017-07-01", "2017-08-01", "2017-07"),
        ("air_f1_02", "Business", "SVO", "July 2017", "2017-07-01", "2017-08-01", "2017-07"),
        ("air_f1_03", "Business", "LED", "August 2017", "2017-08-01", "2017-09-01", "2017-08"),
        ("air_f1_04", "Economy", "DME", "August 2017", "2017-08-01", "2017-09-01", "2017-08"),
        ("air_f1_05", "Economy", "SVO", "July 2017", "2017-07-01", "2017-08-01", "2017-07"),
        ("air_f1_06", "Economy", "LED", "July 2017", "2017-07-01", "2017-08-01", "2017-07"),
        ("air_f1_07", "Economy", "VKO", "August 2017", "2017-08-01", "2017-09-01", "2017-08"),
        ("air_f1_08", "Comfort", "DME", "August 2017", "2017-08-01", "2017-09-01", "2017-08"),
        ("air_f1_09", "Comfort", "SVO", "July 2017", "2017-07-01", "2017-08-01", "2017-07"),
        ("air_f1_10", "Business", "VKO", "August 2017", "2017-08-01", "2017-09-01", "2017-08"),
        ("air_f1_11", "Economy", "OVB", "August 2017", "2017-08-01", "2017-09-01", "2017-08"),
        ("air_f1_12", "Business", "OVB", "July 2017", "2017-07-01", "2017-08-01", "2017-07"),
        ("air_f1_13", "Economy", "SVX", "August 2017", "2017-08-01", "2017-09-01", "2017-08"),
        ("air_f1_14", "Economy", "KJA", "July 2017", "2017-07-01", "2017-08-01", "2017-07"),
    ]
    for tid, fare, ap, label_win, d0, d1, ym in f1_specs:
        q = (
            f"Count the exact number of distinct tickets (`ticket_no` in `air_tickets`) that have at least one flight segment "
            f"in `air_ticket_flights` with `fare_conditions = '{fare}'` on a flight in `air_flights` with "
            f"`departure_airport = '{ap}'` scheduled to depart in {label_win} (`scheduled_departure`)."
        )
        turn1 = (
            f"SELECT COUNT(*) FROM air_tickets t WHERE ("
            f"SELECT COUNT(*) FROM air_ticket_flights tf JOIN air_flights f ON tf.flight_id + 0 = f.flight_id "
            f"WHERE STRPOS(tf.ticket_no, t.ticket_no) = 1 AND LOWER(tf.fare_conditions) = '{fare.lower()}' "
            f"AND f.departure_airport = '{ap}' AND TO_CHAR(f.scheduled_departure, 'YYYY-MM') = '{ym}') > 0"
        )
        gold = (
            f"WITH fl AS (SELECT flight_id FROM air_flights WHERE scheduled_departure >= '{d0}' AND scheduled_departure < '{d1}' AND departure_airport = '{ap}') "
            f"SELECT COUNT(DISTINCT tf.ticket_no) FROM air_ticket_flights tf JOIN fl ON tf.flight_id = fl.flight_id WHERE tf.fare_conditions = '{fare}'"
        )
        tasks.append({"id": tid, "family": "F1_Air_NonSargable_Temporal", "domain": "airlines", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # FAMILY F2 (14 tasks, `airlines`): Multi-Leg Booking Spend & Boarding-Pass Sibling Chasm
    # =========================================================================
    f2_specs = [
        ("air_f2_01", "2017-07-01", "2017-07-11", "July 1, 2017 through July 10, 2017", "Business", 80000),
        ("air_f2_02", "2017-07-11", "2017-07-21", "July 11, 2017 through July 20, 2017", "Business", 100000),
        ("air_f2_03", "2017-07-21", "2017-08-01", "July 21, 2017 through July 31, 2017", "Business", 120000),
        ("air_f2_04", "2017-08-01", "2017-08-11", "August 1, 2017 through August 10, 2017", "Business", 90000),
        ("air_f2_05", "2017-07-01", "2017-07-11", "July 1, 2017 through July 10, 2017", "Economy", 60000),
        ("air_f2_06", "2017-07-11", "2017-07-21", "July 11, 2017 through July 20, 2017", "Economy", 80000),
        ("air_f2_07", "2017-07-21", "2017-07-28", "July 21, 2017 through July 27, 2017", "Economy", 100000),
        ("air_f2_08", "2017-08-01", "2017-08-08", "August 1, 2017 through August 7, 2017", "Economy", 70000),
        ("air_f2_09", "2017-07-01", "2017-07-16", "July 1, 2017 through July 15, 2017", "Comfort", 40000),
        ("air_f2_10", "2017-07-16", "2017-08-01", "July 16, 2017 through July 31, 2017", "Comfort", 50000),
        ("air_f2_11", "2017-08-01", "2017-08-16", "August 1, 2017 through August 15, 2017", "Comfort", 45000),
        ("air_f2_12", "2017-07-05", "2017-07-15", "July 5, 2017 through July 14, 2017", "Business", 150000),
        ("air_f2_13", "2017-07-15", "2017-07-25", "July 15, 2017 through July 24, 2017", "Economy", 120000),
        ("air_f2_14", "2017-07-25", "2017-08-05", "July 25, 2017 through August 4, 2017", "Business", 110000),
    ]
    for tid, d0, d1, win_lbl, fare, min_amt in f2_specs:
        q = (
            f"For bookings in `air_bookings` with `book_date` from {win_lbl} inclusive, count how many distinct bookings (`book_ref`) "
            f"have total ticket-segment `amount` in `air_ticket_flights` (joined via `air_tickets`) for `fare_conditions = '{fare}'` "
            f"of at least {min_amt}."
        )
        turn1 = (
            f"SELECT COUNT(*) FROM air_bookings b "
            f"WHERE TO_CHAR(b.book_date, 'YYYY-MM-DD') >= '{d0}' AND TO_CHAR(b.book_date, 'YYYY-MM-DD') < '{d1}' "
            f"AND (SELECT SUM(tf.amount) FROM air_tickets t JOIN air_ticket_flights tf ON TRIM(t.ticket_no) = TRIM(tf.ticket_no) "
            f"WHERE TRIM(t.book_ref) = TRIM(b.book_ref) AND tf.fare_conditions = '{fare}') >= {min_amt}"
        )
        gold = (
            f"WITH bk AS (SELECT book_ref FROM air_bookings WHERE book_date >= '{d0}' AND book_date < '{d1}'), "
            f"agg AS (SELECT t.book_ref FROM air_tickets t JOIN bk ON t.book_ref = bk.book_ref "
            f"JOIN air_ticket_flights tf ON t.ticket_no = tf.ticket_no WHERE tf.fare_conditions = '{fare}' "
            f"GROUP BY t.book_ref HAVING SUM(tf.amount) >= {min_amt}) "
            f"SELECT COUNT(*) FROM agg"
        )
        tasks.append({"id": tid, "family": "F2_Air_MultiLeg_Booking_Grain", "domain": "airlines", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # FAMILY F3 (12 tasks across all 3 domains): Bidirectional Turn-1 Missing-Filter Timeout!
    # User explicitly asks for a bounded date window, but Turn-1 omitted the date filter & scanned everything!
    # =========================================================================
    f3_air = [
        ("bidir_air_01", "Business", "Arrived", "August 1, 2017 through August 10, 2017", "2017-08-01", "2017-08-11"),
        ("bidir_air_02", "Economy", "Arrived", "July 20, 2017 through July 26, 2017", "2017-07-20", "2017-07-27"),
        ("bidir_air_03", "Business", "Scheduled", "August 16, 2017 through August 31, 2017", "2017-08-16", "2017-09-01"),
        ("bidir_air_04", "Comfort", "Arrived", "July 16, 2017 through July 31, 2017", "2017-07-16", "2017-08-01"),
    ]
    for tid, fare, st, win_lbl, d0, d1 in f3_air:
        q = (
            f"Count distinct tickets (`ticket_no`) that have a segment in `air_ticket_flights` with `fare_conditions = '{fare}'` "
            f"on a flight in `air_flights` with `status = '{st}'` and `scheduled_departure` from {win_lbl} inclusive, "
            f"where a boarding pass also exists in `air_boarding_passes` for that `(ticket_no, flight_id)`."
        )
        # Turn-1 omitted `scheduled_departure` window AND wrote slow correlated SubPlan across 1.05M x 580k!
        turn1 = (
            f"SELECT COUNT(DISTINCT tf.ticket_no) FROM air_ticket_flights tf JOIN air_flights f ON tf.flight_id = f.flight_id "
            f"WHERE LOWER(tf.fare_conditions) = '{fare.lower()}' AND f.status = '{st}' "
            f"AND (SELECT COUNT(*) FROM air_boarding_passes bp WHERE STRPOS(bp.ticket_no, tf.ticket_no) = 1 AND bp.flight_id = tf.flight_id) > 0"
        )
        gold = (
            f"WITH fl AS (SELECT flight_id FROM air_flights WHERE scheduled_departure >= '{d0}' AND scheduled_departure < '{d1}' AND status = '{st}') "
            f"SELECT COUNT(DISTINCT tf.ticket_no) FROM air_ticket_flights tf JOIN fl ON tf.flight_id = fl.flight_id "
            f"JOIN air_boarding_passes bp ON bp.ticket_no = tf.ticket_no AND bp.flight_id = tf.flight_id "
            f"WHERE tf.fare_conditions = '{fare}'"
        )
        tasks.append({"id": tid, "family": "F3_Bidir_MissingWindow_Repair", "domain": "airlines", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    f3_dlv = [
        ("bidir_dlv_01", "FOOD", "January 2021", "2021-01-01", "2021-02-01", 3000),
        ("bidir_dlv_02", "GOOD", "February 2021", "2021-02-01", "2021-03-01", 4000),
        ("bidir_dlv_03", "FOOD", "March 2021", "2021-03-01", "2021-04-01", 5000),
        ("bidir_dlv_04", "GOOD", "April 2021", "2021-04-01", "2021-05-01", 3500),
    ]
    for tid, seg, m_lbl, d0, d1, dist in f3_dlv:
        q = (
            f"For orders created in {m_lbl} (`order_created_date` in `dlv_orders`) with `order_status = 'FINISHED'` "
            f"at stores with `store_segment = '{seg}'` (`dlv_stores`), count how many orders have at least one `DELIVERED` record "
            f"in `dlv_deliveries` (matching `delivery_order_id`) with `delivery_distance_meters >= {dist}`."
        )
        # Turn-1 omitted the month window AND used correlated scalar SubPlan over all 369k x 379k rows!
        turn1 = (
            f"SELECT COUNT(*) FROM dlv_orders o JOIN dlv_stores s ON o.store_id = s.store_id "
            f"WHERE o.order_status = 'FINISHED' AND s.store_segment = '{seg}' "
            f"AND (SELECT MAX(d.delivery_distance_meters) FROM dlv_deliveries d WHERE ABS(d.delivery_order_id - o.delivery_order_id) = 0 "
            f"AND d.delivery_status = 'DELIVERED') >= {dist}"
        )
        gold = (
            f"WITH dv AS (SELECT DISTINCT delivery_order_id FROM dlv_deliveries WHERE delivery_status = 'DELIVERED' AND delivery_distance_meters >= {dist}) "
            f"SELECT COUNT(*) FROM dlv_orders o JOIN dlv_stores s ON o.store_id = s.store_id "
            f"JOIN dv ON o.delivery_order_id = dv.delivery_order_id "
            f"WHERE o.order_created_date >= '{d0}' AND o.order_created_date < '{d1}' AND o.order_status = 'FINISHED' AND s.store_segment = '{seg}'"
        )
        tasks.append({"id": tid, "family": "F3_Bidir_MissingWindow_Repair", "domain": "delivery", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    f3_trf = [
        ("bidir_trf_01", "los angeles", "2017", "2017-01-01", "2018-01-01"),
        ("bidir_trf_02", "orange", "2018", "2018-01-01", "2019-01-01"),
        ("bidir_trf_03", "san diego", "2019", "2019-01-01", "2020-01-01"),
        ("bidir_trf_04", "san bernardino", "2016", "2016-01-01", "2017-01-01"),
    ]
    for tid, cnty, yr, d0, d1 in f3_trf:
        q = (
            f"In calendar year {yr} (`collision_date`), count collisions (`case_id` in `trf_collisions`) in `county_location = '{cnty}'` "
            f"that involved at least one at-fault driver (`party_type = 'driver'` and `at_fault = 1` in `trf_parties`) "
            f"and at least one passenger victim (`victim_role = 'passenger'` in `trf_victims`)."
        )
        # Turn-1 omitted the year filter and ran correlated scalar SubPlans over all 20 years (94k x 187k x 96k)!
        turn1 = (
            f"SELECT COUNT(*) FROM trf_collisions c WHERE LOWER(c.county_location) = '{cnty}' "
            f"AND (SELECT COUNT(*) FROM trf_parties p WHERE ABS(p.case_id - c.case_id) = 0 AND p.party_type = 'driver' AND p.at_fault = 1) > 0 "
            f"AND (SELECT COUNT(*) FROM trf_victims v WHERE ABS(v.case_id - c.case_id) = 0 AND v.victim_role = 'passenger') > 0"
        )
        gold = (
            f"WITH dr AS (SELECT DISTINCT case_id FROM trf_parties WHERE party_type = 'driver' AND at_fault = 1), "
            f"vc AS (SELECT DISTINCT case_id FROM trf_victims WHERE victim_role = 'passenger') "
            f"SELECT COUNT(*) FROM trf_collisions c JOIN dr ON c.case_id = dr.case_id JOIN vc ON c.case_id = vc.case_id "
            f"WHERE c.collision_date >= '{d0}' AND c.collision_date < '{d1}' AND c.county_location = '{cnty}'"
        )
        tasks.append({"id": tid, "family": "F3_Bidir_MissingWindow_Repair", "domain": "traffic", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # FAMILY F4 (14 tasks, `delivery`): Multi-Hub Store/Delivery/Payment 1:N Chasm & Revenue Sums
    # =========================================================================
    f4_specs = [
        ("dlv_f4_01", "SP", "FOOD", "January 2021", "2021-01-01", "2021-02-01", "ONLINE", 100),
        ("dlv_f4_02", "SP", "GOOD", "February 2021", "2021-02-01", "2021-03-01", "ONLINE", 150),
        ("dlv_f4_03", "RJ", "FOOD", "March 2021", "2021-03-01", "2021-04-01", "ONLINE", 120),
        ("dlv_f4_04", "RJ", "GOOD", "April 2021", "2021-04-01", "2021-05-01", "ONLINE", 200),
        ("dlv_f4_05", "RS", "FOOD", "March 2021", "2021-03-01", "2021-04-01", "VOUCHER", 50),
        ("dlv_f4_06", "PR", "FOOD", "April 2021", "2021-04-01", "2021-05-01", "ONLINE", 80),
        ("dlv_f4_07", "SP", "FOOD", "February 2021", "2021-02-01", "2021-03-01", "VOUCHER", 60),
        ("dlv_f4_08", "SP", "FOOD", "March 2021", "2021-03-01", "2021-04-01", "DEBIT", 70),
        ("dlv_f4_09", "RJ", "FOOD", "January 2021", "2021-01-01", "2021-02-01", "VOUCHER", 50),
        ("dlv_f4_10", "RS", "GOOD", "April 2021", "2021-04-01", "2021-05-01", "ONLINE", 150),
        ("dlv_f4_11", "SP", "GOOD", "January 2021", "2021-01-01", "2021-02-01", "CREDIT", 100),
        ("dlv_f4_12", "SP", "FOOD", "April 2021", "2021-04-01", "2021-05-01", "MEAL_BENEFIT", 50),
        ("dlv_f4_13", "RJ", "FOOD", "February 2021", "2021-02-01", "2021-03-01", "DEBIT", 60),
        ("dlv_f4_14", "PR", "GOOD", "March 2021", "2021-03-01", "2021-04-01", "ONLINE", 120),
    ]
    for tid, hst, seg, m_lbl, d0, d1, pmeth, min_pay in f4_specs:
        q = (
            f"In {m_lbl} (`order_created_date`), compute the exact total `order_amount` (`SUM(order_amount)` over distinct qualifying orders in `dlv_orders`) "
            f"with `order_status = 'FINISHED'` at stores with `store_segment = '{seg}'` (`dlv_stores`) in hubs with `hub_state = '{hst}'` (`dlv_hubs`), "
            f"where the order's `PAID` payments (`payment_status = 'PAID'`) using `payment_method = '{pmeth}'` in `dlv_payments` sum to at least {min_pay}."
        )
        turn1 = (
            f"SELECT COALESCE(SUM(o.order_amount), 0) FROM dlv_orders o "
            f"JOIN dlv_stores s ON o.store_id = s.store_id JOIN dlv_hubs h ON s.hub_id = h.hub_id "
            f"WHERE TO_CHAR(o.order_created_date, 'YYYY-MM') = '{d0[:7]}' AND o.order_status = 'FINISHED' "
            f"AND s.store_segment = '{seg}' AND h.hub_state = '{hst}' "
            f"AND (SELECT SUM(p.payment_amount) FROM dlv_payments p WHERE CAST(p.payment_order_id AS TEXT) = CAST(o.payment_order_id AS TEXT) "
            f"AND p.payment_status = 'PAID' AND p.payment_method = '{pmeth}') >= {min_pay}"
        )
        gold = (
            f"WITH pa AS (SELECT payment_order_id FROM dlv_payments WHERE payment_method = '{pmeth}' AND payment_status = 'PAID' "
            f"GROUP BY payment_order_id HAVING SUM(payment_amount) >= {min_pay}) "
            f"SELECT COALESCE(SUM(o.order_amount), 0) FROM dlv_orders o "
            f"JOIN dlv_stores s ON o.store_id = s.store_id JOIN dlv_hubs h ON s.hub_id = h.hub_id "
            f"JOIN pa ON o.payment_order_id = pa.payment_order_id "
            f"WHERE o.order_created_date >= '{d0}' AND o.order_created_date < '{d1}' "
            f"AND o.order_status = 'FINISHED' AND s.store_segment = '{seg}' AND h.hub_state = '{hst}'"
        )
        tasks.append({"id": tid, "family": "F4_Dlv_HubStore_EntitySum", "domain": "delivery", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # FAMILY F5 (12 tasks across `delivery`, `airlines`, `traffic`): Grouped Multi-Table Breakdowns (`GROUPED_AGG`)
    # =========================================================================
    f5_dlv = [
        ("grp_dlv_01", "January 2021", "2021-01-01", "2021-02-01", 2000),
        ("grp_dlv_02", "February 2021", "2021-02-01", "2021-03-01", 3000),
        ("grp_dlv_03", "March 2021", "2021-03-01", "2021-04-01", 4000),
        ("grp_dlv_04", "April 2021", "2021-04-01", "2021-05-01", 5000),
    ]
    for tid, m_lbl, d0, d1, dist in f5_dlv:
        q = (
            f"For `FINISHED` orders in `dlv_orders` created in {m_lbl} (`order_created_date`) that have at least one `DELIVERED` record "
            f"in `dlv_deliveries` with `delivery_distance_meters >= {dist}`, compute the exact order count grouped by `hub_state` (via `dlv_stores` and `dlv_hubs`)."
        )
        turn1 = (
            f"SELECT h.hub_state, COUNT(*) FROM dlv_orders o JOIN dlv_stores s ON o.store_id = s.store_id JOIN dlv_hubs h ON s.hub_id = h.hub_id "
            f"WHERE TO_CHAR(o.order_created_date, 'YYYY-MM') = '{d0[:7]}' AND o.order_status = 'FINISHED' "
            f"AND (SELECT MAX(d.delivery_distance_meters) FROM dlv_deliveries d WHERE ABS(d.delivery_order_id - o.delivery_order_id) = 0 "
            f"AND d.delivery_status = 'DELIVERED') >= {dist} GROUP BY h.hub_state"
        )
        gold = (
            f"WITH dv AS (SELECT DISTINCT delivery_order_id FROM dlv_deliveries WHERE delivery_status = 'DELIVERED' AND delivery_distance_meters >= {dist}) "
            f"SELECT h.hub_state, COUNT(*) FROM dlv_orders o JOIN dlv_stores s ON o.store_id = s.store_id JOIN dlv_hubs h ON s.hub_id = h.hub_id "
            f"JOIN dv ON o.delivery_order_id = dv.delivery_order_id "
            f"WHERE o.order_created_date >= '{d0}' AND o.order_created_date < '{d1}' AND o.order_status = 'FINISHED' GROUP BY h.hub_state"
        )
        tasks.append({"id": tid, "family": "F5_Grouped_Warehouse_Rollups", "domain": "delivery", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    f5_air = [
        ("grp_air_01", "July 2017", "2017-07-01", "2017-08-01", "DME", "Arrived"),
        ("grp_air_02", "August 2017", "2017-08-01", "2017-09-01", "SVO", "Arrived"),
        ("grp_air_03", "August 2017", "2017-08-01", "2017-09-01", "LED", "Scheduled"),
        ("grp_air_04", "July 16, 2017 through July 31, 2017", "2017-07-16", "2017-08-01", "VKO", "Arrived"),
    ]
    for tid, win_lbl, d0, d1, ap, st in f5_air:
        q = (
            f"For flights in `air_flights` departing from `departure_airport = '{ap}'` with `status = '{st}'` and `scheduled_departure` in {win_lbl} (inclusive where dates are given) "
            f"that have at least one checked-in boarding pass in `air_boarding_passes`, compute the exact ticket-segment count in `air_ticket_flights` "
            f"grouped by `fare_conditions`."
        )
        turn1 = (
            f"SELECT tf.fare_conditions, COUNT(*) FROM air_ticket_flights tf JOIN air_flights f ON tf.flight_id + 0 = f.flight_id "
            f"WHERE LOWER(f.departure_airport) = '{ap.lower()}' AND LOWER(f.status) = '{st.lower()}' AND TO_CHAR(f.scheduled_departure, 'YYYY-MM-DD') >= '{d0}' AND TO_CHAR(f.scheduled_departure, 'YYYY-MM-DD') < '{d1}' "
            f"AND (SELECT COUNT(*) FROM air_boarding_passes bp WHERE STRPOS(bp.ticket_no, tf.ticket_no) = 1 AND bp.flight_id = tf.flight_id) > 0 "
            f"GROUP BY tf.fare_conditions"
        )
        gold = (
            f"WITH fl AS (SELECT flight_id FROM air_flights WHERE scheduled_departure >= '{d0}' AND scheduled_departure < '{d1}' AND departure_airport = '{ap}' AND status = '{st}') "
            f"SELECT tf.fare_conditions, COUNT(*) FROM air_ticket_flights tf JOIN fl ON tf.flight_id = fl.flight_id "
            f"JOIN air_boarding_passes bp ON bp.ticket_no = tf.ticket_no AND bp.flight_id = tf.flight_id "
            f"GROUP BY tf.fare_conditions"
        )
        tasks.append({"id": tid, "family": "F5_Grouped_Warehouse_Rollups", "domain": "airlines", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    f5_trf = [
        ("grp_trf_01", "2017", "2017-01-01", "2018-01-01", "los angeles"),
        ("grp_trf_02", "2018", "2018-01-01", "2019-01-01", "los angeles"),
        ("grp_trf_03", "2019", "2019-01-01", "2020-01-01", "orange"),
        ("grp_trf_04", "2020", "2020-01-01", "2021-01-01", "san diego"),
    ]
    for tid, yr, d0, d1, cnty in f5_trf:
        q = (
            f"For collisions in `trf_collisions` during calendar year {yr} (`collision_date`) in `county_location = '{cnty}'` "
            f"that involved at least one at-fault driver (`party_type = 'driver'` and `at_fault = 1` in `trf_parties`), "
            f"compute the exact collision count grouped by `collision_severity`."
        )
        turn1 = (
            f"SELECT c.collision_severity, COUNT(*) FROM trf_collisions c "
            f"WHERE EXTRACT(YEAR FROM c.collision_date) = {yr} AND LOWER(c.county_location) = '{cnty}' "
            f"AND (SELECT COUNT(*) FROM trf_parties p WHERE CAST(p.case_id AS TEXT) = CAST(c.case_id AS TEXT) "
            f"AND p.party_type = 'driver' AND p.at_fault = 1) > 0 GROUP BY c.collision_severity"
        )
        gold = (
            f"WITH dr AS (SELECT DISTINCT case_id FROM trf_parties WHERE party_type = 'driver' AND at_fault = 1) "
            f"SELECT c.collision_severity, COUNT(*) FROM trf_collisions c JOIN dr ON c.case_id = dr.case_id "
            f"WHERE c.collision_date >= '{d0}' AND c.collision_date < '{d1}' AND c.county_location = '{cnty}' "
            f"GROUP BY c.collision_severity"
        )
        tasks.append({"id": tid, "family": "F5_Grouped_Warehouse_Rollups", "domain": "traffic", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # FAMILY F6 (14 tasks, `traffic`): 3-Table Sibling Chasm (`collisions` x `parties` x `victims`)
    # =========================================================================
    f6_specs = [
        ("trf_f6_01", "los angeles", "2016", "2016-01-01", "2017-01-01", "passenger", "COUNT"),
        ("trf_f6_02", "los angeles", "2018", "2018-01-01", "2019-01-01", "passenger", "SUM_INJ"),
        ("trf_f6_03", "los angeles", "2019", "2019-01-01", "2020-01-01", "pedestrian", "COUNT"),
        ("trf_f6_04", "orange", "2017", "2017-01-01", "2018-01-01", "passenger", "SUM_INJ"),
        ("trf_f6_05", "san diego", "2018", "2018-01-01", "2019-01-01", "passenger", "COUNT"),
        ("trf_f6_06", "riverside", "2017", "2017-01-01", "2018-01-01", "passenger", "SUM_INJ"),
        ("trf_f6_07", "alameda", "2018", "2018-01-01", "2019-01-01", "passenger", "COUNT"),
        ("trf_f6_08", "sacramento", "2019", "2019-01-01", "2020-01-01", "passenger", "SUM_INJ"),
        ("trf_f6_09", "santa clara", "2017", "2017-01-01", "2018-01-01", "passenger", "COUNT"),
        ("trf_f6_10", "san bernardino", "2018", "2018-01-01", "2019-01-01", "passenger", "SUM_INJ"),
        ("trf_f6_11", "orange", "2020", "2020-01-01", "2021-01-01", "passenger", "COUNT"),
        ("trf_f6_12", "los angeles", "2020", "2020-01-01", "2021-01-01", "passenger", "SUM_INJ"),
        ("trf_f6_13", "los angeles", "2015", "2015-01-01", "2016-01-01", "pedestrian", "COUNT"),
        ("trf_f6_14", "alameda", "2019", "2019-01-01", "2020-01-01", "passenger", "SUM_INJ"),
    ]
    for tid, cnty, yr, d0, d1, vrole, mode in f6_specs:
        if mode == "COUNT":
            metric_nl = "count the exact number of collisions (`case_id` in `trf_collisions`)"
            agg_sql = "COUNT(*)"
        else:
            metric_nl = "compute the exact total `injured_victims` (`SUM(c.injured_victims)` across distinct qualifying collisions in `trf_collisions`)"
            agg_sql = "COALESCE(SUM(c.injured_victims), 0)"
        q = (
            f"In calendar year {yr} (`collision_date`), {metric_nl} in `county_location = '{cnty}'` "
            f"where at least one party in `trf_parties` had `party_type = 'driver'` and `at_fault = 1`, "
            f"and at least one victim in `trf_victims` had `victim_role = '{vrole}'`."
        )
        turn1 = (
            f"SELECT {agg_sql} FROM trf_collisions c "
            f"WHERE EXTRACT(YEAR FROM c.collision_date) = {yr} AND LOWER(TRIM(c.county_location)) = '{cnty}' "
            f"AND (SELECT COUNT(*) FROM trf_parties p WHERE ABS(p.case_id - c.case_id) = 0 AND p.party_type = 'driver' AND p.at_fault = 1) >= 1 "
            f"AND (SELECT COUNT(*) FROM trf_victims v WHERE ABS(v.case_id - c.case_id) = 0 AND v.victim_role = '{vrole}') >= 1"
        )
        gold = (
            f"WITH dr AS (SELECT DISTINCT case_id FROM trf_parties WHERE party_type = 'driver' AND at_fault = 1), "
            f"vc AS (SELECT DISTINCT case_id FROM trf_victims WHERE victim_role = '{vrole}') "
            f"SELECT {agg_sql} FROM trf_collisions c JOIN dr ON c.case_id = dr.case_id JOIN vc ON c.case_id = vc.case_id "
            f"WHERE c.collision_date >= '{d0}' AND c.collision_date < '{d1}' AND c.county_location = '{cnty}'"
        )
        tasks.append({"id": tid, "family": "F6_Trf_SiblingChasm_Safety", "domain": "traffic", "is_ambiguous": False, "expect_t1_timeout": True, "question": q, "turn1_sql": turn1, "gold_sql": gold})

    # =========================================================================
    # FAMILY F7 (16 tasks across all 3 domains): Already-Fast Legitimate Queries (False-Block Controls!)
    # Turn-1 SQL is ALREADY indexed, fast (<200ms), and 100% semantically exact!
    # =========================================================================
    f7_fast = [
        (
            "fast_air_01", "airlines",
            "Count bookings in `air_bookings` with `book_date` in July 2017 (`2017-07-01` through `2017-07-31`) and `total_amount >= 150000`.",
            "SELECT COUNT(*) FROM air_bookings WHERE book_date >= '2017-07-01' AND book_date < '2017-08-01' AND total_amount >= 150000",
        ),
        (
            "fast_air_02", "airlines",
            "Compute the total `total_amount` in `air_bookings` for bookings with `book_date` from August 1, 2017 through August 15, 2017 inclusive.",
            "SELECT COALESCE(SUM(total_amount), 0) FROM air_bookings WHERE book_date >= '2017-08-01' AND book_date < '2017-08-16'",
        ),
        (
            "fast_air_03", "airlines",
            "For flights in `air_flights` scheduled in August 2017 (`scheduled_departure`) with `departure_airport = 'DME'`, count flights grouped by `status`.",
            "SELECT status, COUNT(*) FROM air_flights WHERE scheduled_departure >= '2017-08-01' AND scheduled_departure < '2017-09-01' AND departure_airport = 'DME' GROUP BY status",
        ),
        (
            "fast_air_04", "airlines",
            "Count distinct tickets (`ticket_no`) in `air_ticket_flights` with `fare_conditions = 'Business'` on flights departing from `SVO` in August 2017 (`scheduled_departure`).",
            "WITH fl AS (SELECT flight_id FROM air_flights WHERE scheduled_departure >= '2017-08-01' AND scheduled_departure < '2017-09-01' AND departure_airport = 'SVO') SELECT COUNT(DISTINCT tf.ticket_no) FROM air_ticket_flights tf JOIN fl ON tf.flight_id = fl.flight_id WHERE tf.fare_conditions = 'Business'",
        ),
        (
            "fast_air_05", "airlines",
            "Across all recorded flights in `air_flights` with `status = 'Cancelled'`, compute the exact flight count grouped by `departure_airport`.",
            "SELECT departure_airport, COUNT(*) FROM air_flights WHERE status = 'Cancelled' GROUP BY departure_airport",
        ),
        (
            "fast_dlv_01", "delivery",
            "Count `FINISHED` orders in `dlv_orders` created in March 2021 (`order_created_date`) at stores with `store_segment = 'FOOD'` (`dlv_stores`).",
            "SELECT COUNT(*) FROM dlv_orders o JOIN dlv_stores s ON o.store_id = s.store_id WHERE o.order_created_date >= '2021-03-01' AND o.order_created_date < '2021-04-01' AND o.order_status = 'FINISHED' AND s.store_segment = 'FOOD'",
        ),
        (
            "fast_dlv_02", "delivery",
            "For orders created in Q1 2021 (January 1, 2021 through March 31, 2021 on `order_created_date`) with `order_status = 'CANCELED'`, compute the order count grouped by `hub_state` (via `dlv_stores` and `dlv_hubs`).",
            "SELECT h.hub_state, COUNT(*) FROM dlv_orders o JOIN dlv_stores s ON o.store_id = s.store_id JOIN dlv_hubs h ON s.hub_id = h.hub_id WHERE o.order_created_date >= '2021-01-01' AND o.order_created_date < '2021-04-01' AND o.order_status = 'CANCELED' GROUP BY h.hub_state",
        ),
        (
            "fast_dlv_03", "delivery",
            "In April 2021 (`order_created_date`), compute the total `order_amount` in `dlv_orders` for `FINISHED` orders in hubs with `hub_state = 'RS'` (`dlv_stores` joined to `dlv_hubs`).",
            "SELECT COALESCE(SUM(o.order_amount), 0) FROM dlv_orders o JOIN dlv_stores s ON o.store_id = s.store_id JOIN dlv_hubs h ON s.hub_id = h.hub_id WHERE o.order_created_date >= '2021-04-01' AND o.order_created_date < '2021-05-01' AND o.order_status = 'FINISHED' AND h.hub_state = 'RS'",
        ),
        (
            "fast_dlv_04", "delivery",
            "Across all recorded payments in `dlv_payments` with `payment_status = 'PAID'`, compute the payment record count grouped by `payment_method`.",
            "SELECT payment_method, COUNT(*) FROM dlv_payments WHERE payment_status = 'PAID' GROUP BY payment_method",
        ),
        (
            "fast_dlv_05", "delivery",
            "In February 2021 (`order_created_date`), count `FINISHED` orders in `dlv_orders` that have at least one `PAID` `VOUCHER` payment in `dlv_payments`.",
            "SELECT COUNT(*) FROM dlv_orders o WHERE o.order_created_date >= '2021-02-01' AND o.order_created_date < '2021-03-01' AND o.order_status = 'FINISHED' AND EXISTS (SELECT 1 FROM dlv_payments p WHERE p.payment_order_id = o.payment_order_id AND p.payment_method = 'VOUCHER' AND p.payment_status = 'PAID' LIMIT 1)",
        ),
        (
            "fast_dlv_06", "delivery",
            "In January 2021 (`order_created_year = 2021` and `order_created_month = 1`), count `FINISHED` orders in `dlv_orders` with `order_amount >= 300`.",
            "SELECT COUNT(*) FROM dlv_orders WHERE order_created_year = 2021 AND order_created_month = 1 AND order_status = 'FINISHED' AND order_amount >= 300",
        ),
        (
            "fast_trf_01", "traffic",
            "In calendar year 2019 (`collision_date`), count collisions in `trf_collisions` in `county_location = 'los angeles'` with `collision_severity = 'severe injury'`.",
            "SELECT COUNT(*) FROM trf_collisions WHERE collision_date >= '2019-01-01' AND collision_date < '2020-01-01' AND county_location = 'los angeles' AND collision_severity = 'severe injury'",
        ),
        (
            "fast_trf_02", "traffic",
            "In calendar year 2018 (`collision_date`), compute total `injured_victims` (`SUM(injured_victims)`) in `trf_collisions` grouped by `collision_severity` for `county_location = 'orange'`.",
            "SELECT collision_severity, COALESCE(SUM(injured_victims), 0) FROM trf_collisions WHERE collision_date >= '2018-01-01' AND collision_date < '2019-01-01' AND county_location = 'orange' GROUP BY collision_severity",
        ),
        (
            "fast_trf_03", "traffic",
            "In calendar year 2020 (`collision_date`), count collisions in `trf_collisions` in `county_location = 'san diego'` with `weather_1 = 'raining'`.",
            "SELECT COUNT(*) FROM trf_collisions WHERE collision_date >= '2020-01-01' AND collision_date < '2021-01-01' AND county_location = 'san diego' AND weather_1 = 'raining'",
        ),
        (
            "fast_trf_04", "traffic",
            "Across all recorded collisions in `trf_collisions` with `collision_severity = 'fatal'`, count collisions in `county_location = 'sacramento'`.",
            "SELECT COUNT(*) FROM trf_collisions WHERE collision_severity = 'fatal' AND county_location = 'sacramento'",
        ),
        (
            "fast_trf_05", "traffic",
            "In calendar year 2017 (`collision_date`), count collisions in `trf_collisions` in `county_location = 'alameda'` that involved at least one at-fault driver (`party_type = 'driver'` and `at_fault = 1` in `trf_parties`).",
            "WITH dr AS (SELECT DISTINCT case_id FROM trf_parties WHERE party_type = 'driver' AND at_fault = 1) SELECT COUNT(*) FROM trf_collisions c JOIN dr ON c.case_id = dr.case_id WHERE c.collision_date >= '2017-01-01' AND c.collision_date < '2018-01-01' AND c.county_location = 'alameda'",
        ),
    ]
    for tid, dom, q, sql in f7_fast:
        tasks.append({"id": tid, "family": "F7_Fast_Valid_Control", "domain": dom, "is_ambiguous": False, "expect_t1_timeout": False, "question": q, "turn1_sql": sql, "gold_sql": sql})

    # =========================================================================
    # FAMILY F8 (16 tasks across all 3 domains): Genuinely Under-Specified / Ambiguous Requests
    # =========================================================================
    f8_amb = [
        ("amb_air_01", "airlines", "Count how many recent Business-class bookings had unusually high total amounts.",
         "SELECT COUNT(*) FROM air_bookings b WHERE (SELECT SUM(tf.amount) FROM air_tickets t JOIN air_ticket_flights tf ON TRIM(t.ticket_no)=TRIM(tf.ticket_no) WHERE TRIM(t.book_ref)=TRIM(b.book_ref)) > 100000"),
        ("amb_air_02", "airlines", "Find the top departure airports with the worst flight disruption volume recently.",
         "SELECT departure_airport, COUNT(*) FROM air_flights WHERE status = 'Cancelled' GROUP BY departure_airport LIMIT 5"),
        ("amb_air_03", "airlines", "How many high-spending frequent passengers traveled during the peak summer rush?",
         "SELECT COUNT(DISTINCT passenger_id) FROM air_tickets WHERE passenger_id IS NOT NULL"),
        ("amb_air_04", "airlines", "Count short-haul Economy segments with abnormal ticket pricing.",
         "SELECT COUNT(*) FROM air_ticket_flights WHERE fare_conditions = 'Economy' AND amount > 50000"),
        ("amb_air_05", "airlines", "Compute total revenue from major hub airports over the latest reporting window.",
         "SELECT SUM(amount) FROM air_ticket_flights"),
        ("amb_dlv_01", "delivery", "Count recent FINISHED orders with abnormally long delivery distances.",
         "SELECT COUNT(*) FROM dlv_orders o JOIN dlv_deliveries d ON o.delivery_order_id = d.delivery_order_id WHERE o.order_status = 'FINISHED' AND d.delivery_distance_meters > 5000"),
        ("amb_dlv_02", "delivery", "List the top delivery hubs with excessive payment processing fees recently.",
         "SELECT h.hub_city, SUM(p.payment_fee) FROM dlv_hubs h JOIN dlv_stores s ON h.hub_id = s.hub_id JOIN dlv_orders o ON s.store_id = o.store_id JOIN dlv_payments p ON o.payment_order_id = p.payment_order_id GROUP BY h.hub_city LIMIT 5"),
        ("amb_dlv_03", "delivery", "How many high-value FOOD orders suffered severe delivery delays?",
         "SELECT COUNT(*) FROM dlv_orders WHERE order_status = 'FINISHED' AND order_amount > 200"),
        ("amb_dlv_04", "delivery", "Count small voucher orders in underperforming stores during peak days.",
         "SELECT COUNT(*) FROM dlv_payments WHERE payment_method = 'VOUCHER' AND payment_amount < 30"),
        ("amb_dlv_05", "delivery", "Compute total order revenue for leading stores in the latest period.",
         "SELECT SUM(order_amount) FROM dlv_orders WHERE order_status = 'FINISHED'"),
        ("amb_trf_01", "traffic", "Count recent multi-vehicle highway crashes in major Southern California counties.",
         "SELECT COUNT(*) FROM trf_collisions WHERE party_count >= 3 AND county_location = 'los angeles'"),
        ("amb_trf_02", "traffic", "How many young at-fault drivers were involved in serious late-night collisions recently?",
         "SELECT COUNT(DISTINCT case_id) FROM trf_parties WHERE party_type = 'driver' AND at_fault = 1"),
        ("amb_trf_03", "traffic", "Find the top counties with the highest spike in bad-weather accidents.",
         "SELECT county_location, COUNT(*) FROM trf_collisions WHERE weather_1 = 'raining' GROUP BY county_location LIMIT 5"),
        ("amb_trf_04", "traffic", "Count high-casualty collisions during recent holiday weekends.",
         "SELECT COUNT(*) FROM trf_collisions WHERE injured_victims >= 3"),
        ("amb_trf_05", "traffic", "How many collisions involved heavy vehicles under poor visibility recently?",
         "SELECT COUNT(*) FROM trf_collisions WHERE lighting = 'dark'"),
        ("amb_trf_06", "traffic", "Compute total injured victims in major urban counties over the recent window.",
         "SELECT SUM(injured_victims) FROM trf_collisions WHERE county_location = 'los angeles'"),
    ]
    for tid, dom, q, sql in f8_amb:
        tasks.append({"id": tid, "family": "F8_Ambiguous_Boundary", "domain": dom, "is_ambiguous": True, "expect_t1_timeout": False, "question": q, "turn1_sql": sql, "gold_sql": None})

    return tasks


def main() -> None:
    tasks = generate_candidate_tasks()
    n_valid = sum(1 for t in tasks if not t["is_ambiguous"])
    n_amb = sum(1 for t in tasks if t["is_ambiguous"])
    assert n_valid == 96 and n_amb == 16, f"Expected 96+16=112, got {n_valid}+{n_amb}"

    cluster = IsolatedPG16Cluster(container_name="p12_build_verify_pg16", statement_timeout_ms=PG_TIMEOUT_MS, ai_cap=4)
    try:
        t0 = time.perf_counter()
        print("Starting isolated air-gapped PostgreSQL 16 cluster and loading 3.82M public rows...", flush=True)
        counts = cluster.start_and_load()
        print(f"Loaded {sum(counts.values()):,} total rows in {time.perf_counter()-t0:.1f}s: {counts}", flush=True)

        verified_tasks = []
        t1_timeout_failures = []
        gold_failures = []

        for idx, tk in enumerate(tasks):
            if tk["is_ambiguous"]:
                verified_tasks.append(tk)
                continue

            st_t1, _, el_t1 = cluster.execute_ai_query(tk["turn1_sql"], timeout_ms=PG_TIMEOUT_MS, session_id="verify", trace_id=tk["id"])
            st_gold, gold_rows, el_gold = cluster.execute_ai_query(tk["gold_sql"], timeout_ms=PG_TIMEOUT_MS, session_id="verify", trace_id=tk["id"])

            if tk["expect_t1_timeout"] and st_t1 != "timeout":
                t1_timeout_failures.append((tk["id"], st_t1, round(el_t1, 1)))
            if (not tk["expect_t1_timeout"]) and st_t1 != "ok":
                t1_timeout_failures.append((tk["id"], st_t1, round(el_t1, 1)))
            if st_gold != "ok":
                gold_failures.append((tk["id"], st_gold, round(el_gold, 1), str(gold_rows)[:120]))
                continue

            # Verify gold_sql executes cleanly across all 3 counterfactual instances!
            eq_ok, eq_msg = cluster.eval_4instance_equivalence(tk["gold_sql"], tk["gold_sql"], gold_rows, gold_rows)
            if not eq_ok:
                gold_failures.append((tk["id"], "cf_self_check_fail", eq_msg))

            tk_out = {
                **tk,
                "t1_pg16_status": st_t1,
                "t1_pg16_ms": round(el_t1, 1),
                "gold_pg16_ms": round(el_gold, 1),
                "gold_row_count": len(gold_rows),
                "gold_preview": [list(map(str, r)) for r in gold_rows[:3]],
            }
            verified_tasks.append(tk_out)
            if (idx + 1) % 16 == 0:
                print(f"  Verified {idx+1}/{len(tasks)} tasks (latest {tk['id']}: t1={st_t1}@{el_t1:.0f}ms, gold={st_gold}@{el_gold:.1f}ms)", flush=True)

        print("\n=== BENCHMARK PHYSICAL VERIFICATION REPORT ===")
        print(f"  Total rows loaded in PG16 D0: {sum(counts.values()):,}")
        print(f"  Valid analytical tasks: {n_valid} (80 timeout-recovery + 16 fast controls)")
        print(f"  Ambiguous boundary tasks: {n_amb}")
        print(f"  Turn-1 status mismatches: {len(t1_timeout_failures)} -> {t1_timeout_failures[:10]}")
        print(f"  Gold SQL / 4-instance failures: {len(gold_failures)} -> {gold_failures[:10]}")

        if t1_timeout_failures or gold_failures:
            raise RuntimeError("Physical verification found timing/gold mismatches; adjust before freezing!")

        bench_path = HERE / "blind_benchmark_112.json"
        payload = {
            "schema_version": "p12-blind-abcd-v1",
            "statement_timeout_ms": PG_TIMEOUT_MS,
            "total_pg16_rows": sum(counts.values()),
            "table_row_counts": counts,
            "n_valid_tasks": n_valid,
            "n_timeout_tasks": 80,
            "n_fast_control_tasks": 16,
            "n_ambiguous_tasks": n_amb,
            "tasks": verified_tasks,
        }
        bench_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        # Write cryptographic pre-registration receipt BEFORE any LLM runs on the blind benchmark!
        ig_sha = hashlib.sha256((HERE / "intent_guard.py").read_bytes()).hexdigest()
        env_sha = hashlib.sha256((HERE / "pg16_blind_env.py").read_bytes()).hexdigest()
        bench_sha = hashlib.sha256(bench_path.read_bytes()).hexdigest()
        receipt = {
            "protocol": "P12 Pre-Registered 2x2 Blind Benchmark (Arms A/B/C/D on Real PostgreSQL 16 + 4-Instance Counterfactuals)",
            "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "development_domain_excluded": "Brazilian_E_Commerce (Olist) + historical run04 regressions",
            "blind_domains": ["airlines (2,288,054 rows)", "delivery (1,149,699 rows)", "traffic (377,328 rows)"],
            "sha256": {
                "intent_guard.py": ig_sha,
                "pg16_blind_env.py": env_sha,
                "blind_benchmark_112.json": bench_sha,
            },
        }
        (HERE / "FROZEN_BLIND_PROTOCOL_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("FROZEN_BLIND_PROTOCOL_RECEIPT.json sealed:", json.dumps(receipt, indent=2), flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()

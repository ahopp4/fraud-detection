from risk_rules import label_risk, score_transaction


def make_tx(**overrides):
    """A plain, low-risk transaction; tests change one field at a time."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = make_tx(amount_usd=1200)
    assert score_transaction(tx) >= 25


def test_baseline_transaction_scores_zero():
    assert score_transaction(make_tx()) == 0


def test_high_risk_device_adds_risk():
    assert score_transaction(make_tx(device_risk_score=85)) == 25
    assert score_transaction(make_tx(device_risk_score=50)) == 10


def test_international_adds_risk():
    assert score_transaction(make_tx(is_international=1)) == 15


def test_high_velocity_adds_risk():
    assert score_transaction(make_tx(velocity_24h=8)) == 20
    assert score_transaction(make_tx(velocity_24h=4)) == 5


def test_prior_chargebacks_add_risk():
    assert score_transaction(make_tx(prior_chargebacks=3)) == 20
    assert score_transaction(make_tx(prior_chargebacks=1)) == 5


def test_riskier_signals_never_lower_the_score():
    base = score_transaction(make_tx())
    for field, risky_value in [
        ("device_risk_score", 85),
        ("is_international", 1),
        ("velocity_24h", 8),
        ("prior_chargebacks", 3),
        ("failed_logins_24h", 6),
        ("amount_usd", 1500),
    ]:
        assert score_transaction(make_tx(**{field: risky_value})) > base, field


def test_all_red_flags_score_high_and_cap_at_100():
    tx = make_tx(
        device_risk_score=90,
        is_international=1,
        amount_usd=1500,
        velocity_24h=9,
        failed_logins_24h=6,
        prior_chargebacks=3,
    )
    assert score_transaction(tx) == 100
    assert label_risk(score_transaction(tx)) == "high"

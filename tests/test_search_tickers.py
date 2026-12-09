from src.search_tickers import to_ref_ticker


def test_to_ref_ticker_converts_yellow_key_suffix():
    assert to_ref_ticker("MOZ22<cmdty>") == "MOZ22 Comdty"
    assert to_ref_ticker("ESTRON<index>") == "ESTRON Index"
    assert to_ref_ticker(".CO000175 G<index>") == ".CO000175 G Index"


def test_to_ref_ticker_leaves_standard_form_untouched():
    assert to_ref_ticker("SX5E Index") == "SX5E Index"

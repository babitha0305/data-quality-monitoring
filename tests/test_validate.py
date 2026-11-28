from dq.validate import validate_frame


def test_valid_file_passes(clean_df, cfg):
    assert validate_frame(clean_df, cfg) == []


def test_missing_column_is_rejected(clean_df, cfg):
    errors = validate_frame(clean_df.drop(columns=["status"]), cfg)
    assert errors and "status" in errors[0]


def test_unknown_line_is_rejected(clean_df, cfg):
    clean_df.loc[0, "line"] = "L9"
    assert any("line has unknown values ['L9']" in e for e in validate_frame(clean_df, cfg))


def test_bad_date_and_text_measurement_are_rejected(clean_df, cfg):
    clean_df["measured_value"] = clean_df.measured_value.astype(object)
    clean_df.loc[0, "test_date"] = "not-a-date"
    clean_df.loc[1, "measured_value"] = "ERR"
    errors = " ".join(validate_frame(clean_df, cfg))
    assert "test_date" in errors and "non-numeric" in errors


def test_mostly_empty_column_is_a_broken_feed(clean_df, cfg):
    clean_df.loc[:40, "measured_value"] = None
    assert any("measured_value is" in e for e in validate_frame(clean_df, cfg))

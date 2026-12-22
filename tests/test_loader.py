import io

import pandas as pd
import pytest

from src.data.loader import get_dataset_summary, load_demand_csv


def _make_csv_buffer(
    rows: list[str],
    header: str = "Hora,Real,Prevista,Programada",
) -> io.StringIO:
    """Construye un CSV en memoria para no depender de archivos en data/."""
    return io.StringIO("\n".join([header, *rows]))


class TestDemandLoader:
    def test_load_valid_csv_from_stringio(self):
        csv_buffer = _make_csv_buffer(
            [
                "2025-01-01 00:10,25200,25150,25100",
                "2025-01-01 00:00,25000,24950,24900",
                "2025-01-01 00:05,25100,25050,25000",
            ]
        )

        df = load_demand_csv(csv_buffer)

        assert len(df) == 3
        assert list(df.index) == [0, 1, 2]
        assert pd.api.types.is_datetime64_any_dtype(df["Hora"])
        assert df["Hora"].is_monotonic_increasing
        assert not df["Hora"].duplicated().any()
        assert df["Hora"].iloc[0] == pd.Timestamp("2025-01-01 00:00")

    @pytest.mark.parametrize("missing_column", ["Real", "Programada"])
    def test_load_missing_columns_raises_value_error(self, missing_column):
        cols = ["Hora", "Real", "Prevista", "Programada"]
        cols.remove(missing_column)
        csv_buffer = _make_csv_buffer(
            ["2025-01-01 00:00,25000,24950"],
            header=",".join(cols),
        )

        with pytest.raises(ValueError, match="Faltan columnas obligatorias"):
            load_demand_csv(csv_buffer)

    def test_load_deduplicates_timestamps(self):
        csv_buffer = _make_csv_buffer(
            [
                "2025-01-01 00:00,25000,24950,24900",
                "2025-01-01 00:00,25050,24950,24900",
                "2025-01-01 00:05,25100,25050,25000",
            ]
        )

        df = load_demand_csv(csv_buffer)

        assert len(df) == 2
        assert not df["Hora"].duplicated().any()
        # loader.py usa keep="last" tras ordenar con mergesort estable
        assert df.loc[0, "Real"] == pytest.approx(25050.0)

    def test_get_dataset_summary_keys_and_values(self):
        df = pd.DataFrame(
            {
                "Hora": pd.to_datetime(
                    [
                        "2025-01-01 00:00",
                        "2025-01-01 00:05",
                        "2025-01-01 00:10",
                    ]
                ),
                "Real": [100.0, 200.0, 300.0],
                "Prevista": [105.0, 195.0, 305.0],
                "Programada": [102.0, 198.0, 302.0],
            }
        )

        summary = get_dataset_summary(df)

        expected_keys = {
            "rows",
            "start_date",
            "end_date",
            "null_counts",
            "real_mean",
            "real_min",
            "real_max",
            "real_std",
        }
        assert set(summary.keys()) == expected_keys
        assert summary["rows"] == 3
        assert summary["start_date"] == pd.Timestamp("2025-01-01 00:00")
        assert summary["end_date"] == pd.Timestamp("2025-01-01 00:10")
        assert summary["real_mean"] == pytest.approx(200.0)
        assert summary["real_min"] == pytest.approx(100.0)
        assert summary["real_max"] == pytest.approx(300.0)
        assert summary["real_std"] == pytest.approx(100.0)
        assert all(count == 0 for count in summary["null_counts"].values())

    def test_load_nonexistent_file_raises(self, tmp_path):
        missing_path = tmp_path / "no_existe.csv"

        with pytest.raises(FileNotFoundError):
            load_demand_csv(missing_path)

    def test_load_invalid_date_and_numeric_raises(self):
        bad_date_csv = _make_csv_buffer(["fecha-mala,25000,24950,24900"])
        with pytest.raises(ValueError, match="Hora"):
            load_demand_csv(bad_date_csv)

        bad_num_csv = _make_csv_buffer(["2025-01-01 00:00,no-num,24950,24900"])
        with pytest.raises(ValueError, match="Real"):
            load_demand_csv(bad_num_csv)

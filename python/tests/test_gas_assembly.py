"""Closed-loop pressure control through the native .fsim and retained-results paths."""

from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from frankensim import FrankenSimClient


class TestGasPressureRegulator(TestCase):
    def test_sampled_compression_heats_sealed_nitrogen(self):
        gallery = Path(__file__).resolve().parents[2] / "examples" / "assemblies"
        client = FrankenSimClient()
        with TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "regulator.db"
            run = client.run(
                gallery / "gas_pressure_regulator.fsim",
                ledger,
                materials=[gallery / "packs" / "nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk"],
                analysis="transient",
            )
            evidence = client.explain_assembly(run.run_id, ledger)

        self.assertEqual((run.status, run.analysis), ("completed", "transient"))
        probe = next(p for p in evidence.probe_series["probes"] if p["name"] == "gas_temp")
        self.assertEqual(probe["unit"], "K")
        temperatures = probe["values"]
        self.assertEqual(len(temperatures), 97)
        self.assertAlmostEqual(temperatures[0], 300.0, places=10)

        # Isentropic ideal diatomic gas near 300 K: p V^gamma and T V^(gamma-1)
        # are constant. The native nitrogen card has temperature-dependent cp.
        gamma = 1.4
        initial_volume = pi * 0.15**2 * 0.20
        volume = initial_volume
        dt = 1.0 / 4096.0
        for step, measured in enumerate(temperatures[1:]):
            if step % 16 == 0:
                pressure = 90_000.0 * (initial_volume / volume) ** gamma
                compression_rate = 1.0e-5 * (93_000.0 - pressure)
            volume -= dt * compression_rate
            expected = 300.0 * (initial_volume / volume) ** (gamma - 1.0)
            self.assertAlmostEqual(measured, expected, delta=0.012, msg=f"step {step + 1}")
        self.assertLess(abs(evidence.window_ledger["energy_residual_j"]), 1.0e-8)

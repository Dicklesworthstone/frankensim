"""Closed-loop pressure control through the native .fsim and retained-results paths."""

from math import isfinite, pi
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
        probes = {p["name"]: p for p in evidence.probe_series["probes"]}
        for name, unit in [
            ("gas_temp", "K"),
            ("gas_pressure", "Pa"),
            ("gas_volume", "m^3"),
            ("gas_energy", "J"),
        ]:
            self.assertEqual(probes[name]["unit"], unit)
            self.assertEqual(len(probes[name]["values"]), 97)
            self.assertTrue(all(isfinite(value) for value in probes[name]["values"]))
        temperatures = probes["gas_temp"]["values"]
        pressures = probes["gas_pressure"]["values"]
        volumes = probes["gas_volume"]["values"]
        energies = probes["gas_energy"]["values"]
        self.assertAlmostEqual(temperatures[0], 300.0, places=10)
        self.assertAlmostEqual(pressures[0], 90_000.0, delta=1.0e-8)

        # Isentropic ideal diatomic gas near 300 K: p V^gamma and T V^(gamma-1)
        # are constant. The native nitrogen card has temperature-dependent cp.
        gamma = 1.4
        initial_volume = pi * 0.15**2 * 0.20
        self.assertAlmostEqual(volumes[0], initial_volume, delta=1.0e-15)
        volume = initial_volume
        dt = 1.0 / 4096.0
        for step, measured in enumerate(temperatures[1:]):
            if step % 16 == 0:
                pressure = 90_000.0 * (initial_volume / volume) ** gamma
                compression_rate = 1.0e-5 * (93_000.0 - pressure)
            volume -= dt * compression_rate
            expected = 300.0 * (initial_volume / volume) ** (gamma - 1.0)
            self.assertAlmostEqual(measured, expected, delta=0.012, msg=f"step {step + 1}")

        # The controller must sample accepted pressure every 16 steps and hold
        # its volume-rate command in between; a continuous or one-step-late
        # feedback law would give a different trajectory.
        setpoint = 93_000.0
        gas_constant_inventory = 90_000.0 * initial_volume / 300.0
        for step in range(1, len(pressures)):
            if (step - 1) % 16 == 0:
                held_rate = 1.0e-5 * (setpoint - pressures[step - 1])
            expected_volume = volumes[step - 1] - dt * held_rate
            self.assertAlmostEqual(
                volumes[step], expected_volume, delta=2.0e-14, msg=f"step {step}"
            )
            self.assertGreater(pressures[step], pressures[step - 1])
            self.assertLess(pressures[step], setpoint)
            self.assertAlmostEqual(
                pressures[step] * volumes[step] / temperatures[step],
                gas_constant_inventory,
                delta=1.0e-11,
                msg=f"ideal-gas inventory at step {step}",
            )

            # Insulation and fixed mass leave only compression work. Along
            # this monotone compression, integral p*(-dV) lies between the
            # endpoint pressures times the lost volume. No constant-Cv energy
            # approximation or positive absolute energy datum is assumed.
            compressed_volume = volumes[step - 1] - volumes[step]
            energy_gain = energies[step] - energies[step - 1]
            self.assertGreater(compressed_volume, 0.0)
            self.assertGreaterEqual(
                energy_gain, pressures[step - 1] * compressed_volume - 1.0e-9
            )
            self.assertLessEqual(
                energy_gain, pressures[step] * compressed_volume + 1.0e-9
            )
        self.assertLess(setpoint - pressures[-1], 0.2 * (setpoint - pressures[0]))

        # The controller's source account supplies the gas's gain. Inspect
        # the gas node, since source and gas changes cancel in system totals.
        gas_node = next(
            node for node in evidence.window_ledger["nodes"] if node["name"] == "gas"
        )
        energy_gain = energies[-1] - energies[0]
        self.assertGreater(energy_gain, 0.0)
        self.assertAlmostEqual(energy_gain, gas_node["stored_change_j"], delta=1.0e-8)
        self.assertAlmostEqual(energy_gain, gas_node["port_energy_in_j"], delta=1.0e-8)
        totals = evidence.window_ledger["totals"]
        self.assertLess(abs(totals["energy_residual_j"]), 1.0e-8)
        self.assertEqual(totals["sink_heat_j"], 0.0)

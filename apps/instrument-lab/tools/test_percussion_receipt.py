"""Legacy stderr formats emitted by percussion/{main,stereo,snare,hihat_play}.rs."""
import unittest

from percussion_receipt import read_receipt

BAKE = ("receiver 0 BEM bake: panels=1024, inputs=3, band_hz=[40.0, 960.0], training=21, "
        "order_selection=20, independent_audit=40, min_panels_per_wavelength=8, max_error=0.02, "
        "worst_input_rms=0.01")
SUCCESS = ("pressure WAV: frames=48000, channels=1, rate_hz=48000, full_scale_pa=2, clips=0, "
           "peak_pa=0.4, decimator_delay_frames=47; no channel normalization; acceleration is "
           "step-average tagged at step end")
SHELL = ("shell input=supplied profile, mass_kg=0.8,modes=3,facets=80,max_edge_m=0.03,band_hz=50..1200; "
         "stand felt, stick and contact remain estimated; no calibration or full-band claim\n"
         "modal frequencies_hz=[0.0, 143.2, 362.1]")
DRUM = ("drum input=supplied SI specification; clear_radius_m=0.15, depth_m=0.15, outer_radius_m=0.16, "
        "head_window_hz=[80.0, 500.0], radial_intervals=8, azimuths=16, strike_xy_m=None; barrel=rigid, "
        "rigid hoops, declared gas and estimated stick/contact; no specimen certification")
HEAD = ("head 0: film_mass_kg=0.2,frequencies_hz=[88.3, 147.1], tension_n_m=4800, damping_ratio=0.001; "
        "material authority belongs to the input, not a brand name")
WIRE = ("snare bank: strands=20, modal_coordinates=160, contact_points=240, line_mass_kg_m=0.01, "
        "total_wire_mass_kg=0.06, clearance_m=0.00002; declared coil/tension/loss, no measured-status "
        "inference; no direct wire radiation")
PAIR = ("paired cymbals: upper_modes=10, lower_modes=8, contact_sites=10, one joint mechanics; supplied "
        "masses/geometry and authored contact, not a calibrated hi-hat; axial carriage; "
        "maximum_rigid_shell_angle_rad=None; squeeze_film=none")


def stderr(*lines):
    return "\n".join(lines)


class LegacyReceiptTests(unittest.TestCase):
    def test_shell_uses_audit_band_and_positive_modes(self):
        log = stderr(SHELL, BAKE, BAKE.replace("receiver 0", "receiver 1"), SUCCESS.replace("channels=1", "channels=2"))
        receipt = read_receipt(log, "splash-mic")
        self.assertEqual(receipt["structural_mode_count"], 2)
        self.assertEqual(receipt["fitted_acoustic_band_hz"], [40, 960])
        self.assertEqual(receipt["receipt_source"], "legacy_stderr")
        self.assertEqual(receipt["bench_verdict"], "not_run")
        self.assertEqual(receipt["channels"], 2)

    def test_heads_wires_and_rigid_shell_coordinates(self):
        heads = stderr(DRUM, HEAD, HEAD.replace("head 0", "head 1"))
        for command, details, count in (("drum-stretch-mic", heads, 4),
                                        ("snare-off-mic", stderr(heads, WIRE), 164),
                                        ("hihat-wav", PAIR, 16),
                                        ("hihat-wav", PAIR.replace("None", "Some(0.02)"), 12)):
            with self.subTest(command=command, count=count):
                self.assertEqual(read_receipt(stderr(details, BAKE, SUCCESS), command)["structural_mode_count"], count)

    def test_ambiguous_or_incomplete_logs_are_refused(self):
        for log, command in (
            (stderr(SHELL, BAKE, SUCCESS, "percussion_wav_receipt {}"), "splash-mic"),
            (stderr(SHELL, BAKE, SUCCESS, "percussion_wav_receipt"), "splash-mic"),
            (stderr(SHELL, DRUM, BAKE, SUCCESS), "splash-mic"),
            (stderr(SHELL, BAKE, SUCCESS[:40]), "splash-mic"),
            (stderr(SHELL, SUCCESS), "splash-mic"),
            (stderr(SHELL, BAKE, BAKE, SUCCESS.replace("channels=1", "channels=2")), "splash-mic"),
            (stderr(SHELL, BAKE, BAKE.replace("receiver 0", "receiver 1").replace("960", "350"),
                    SUCCESS.replace("channels=1", "channels=2")), "splash-mic"),
            (stderr(HEAD, BAKE, SUCCESS), "snare-wav"),
            (stderr(DRUM.replace("barrel=rigid", "barrel=elastic shell"), BAKE, SUCCESS), "drum-wav"),
            (stderr(DRUM, HEAD, HEAD.replace("head 0", "head 1"), WIRE, "snare carrier: rail_mass_kg=0.02",
                    BAKE, SUCCESS), "snare-mic"),
            (stderr(PAIR.replace("None", "unknown"), BAKE, SUCCESS), "hihat-wav"),
        ):
            with self.subTest(log=log, command=command), self.assertRaises(ValueError):
                read_receipt(log, command)

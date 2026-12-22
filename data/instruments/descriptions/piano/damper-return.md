# Concert action damper return

The 4 mm head stroke is an estimate. A [Piano Technicians Guild discussion
of lift](https://my.ptg.org/communities/community-home/digestviewer/viewthread?CommunityKey=6265a40b-9fd2-4152-a628-bd7c7d770cbf&GroupId=43&MID=636658&hlmlt=VT&tab=digestviewer)
quotes 3.5–4 mm for a Schimmel grand. The model takes the upper end as
total travel. We have no measurement of the recording instrument.

[Steinway's Spirio calibration](https://spirio-service-manual.steinway.com/service/lp-pedal-calibration)
places the contact point at a third of the solenoid stroke. We assume
proportional trapwork and apply this fraction to the 18 mm pedal of the
concert action. The action's estimated 3 mm free play leaves 15 mm of
active travel. Thus 3/15 of the 4 mm head stroke, or 0.8 mm, unloads the
facing. Pedal travel after free play sets the rail height. The key tail
begins to lift the same head at 4.5 mm of front dip and reaches full lift
at 10 mm. A sostenuto catch supports the raised head. The highest support
wins. The gravity follower in `fs-impact-strings` can separate from it
on the return. Its normal acceleration is 9.80665 m/s².

To replay the actual underlever trajectories, run
`python3 apps/instrument-lab/tools/steinway_trace.py ACTION_DIR NEW.csv`
on the concert action output and pass that CSV and `--guided` to the
`steinway` example. Key and pedal displacement samples at 2 kHz are
held on the 48 kHz solver clock. The `support` and `sustain` event values
are fractions of the full head stroke. A new trajectory on the same key
replaces the old one on its first sample. The `release` alternative accepts
speed at the head in m/s. With no prescribed motion, a plain note-off
removes the key support. The `damperGuide` object in the description gives
the SI parameters and `guides.f32` carries 88 little-endian heights in
metres at 120 Hz. Bare treble strings have no head and report zero.

The live keyboard estimates support speed from MIDI note-off velocity.
At the centre it uses 4 mm in 35.5 ms, the typical keybed-to-pickup
interval observed in the simulated 4,848-stroke fixed-release action.
The assumed range is half to twice this speed. A controller that sends
zero release velocity uses the centre estimate. No acoustic recording
enters this mapping.

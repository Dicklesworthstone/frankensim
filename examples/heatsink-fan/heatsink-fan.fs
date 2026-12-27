(study "heatsink-fan-journey-a"
  (seed 0x7)
  (versions (constellation :lock "2026-07"))
  (budget (wall 60s) (mem 128MiB))
  (capability :cores 1 :mem 128MiB :wall 60s :ops (cooling.*))
  (let project (cooling.project "heatsink-fan.fsim"
    :hash "3494c0dc3bd9f0c063bd9a9db76a9bc08a84e20a14f7947c4918230deb27cd12"))
  (cooling.import project :sources ("heatsink.stl") :unit "m" :max-hole-edges 0)
  (cooling.run project :materials ("../../data/reference-project/aa6061.fsmcdpk")))

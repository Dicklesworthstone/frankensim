(study "heatsink-fan-journey-a"
  (seed 0x7)
  (versions (constellation :lock "2026-07"))
  (budget (wall 60s) (mem 128MiB))
  (capability :cores 1 :mem 128MiB :wall 60s :ops (cooling.*))
  (let project (cooling.project "heatsink-fan.fsim"
    :hash "3cc8a7efe617b7eb4c11a48307da0cbba4140a46590a52b597e94c43d0f26d70"))
  (cooling.import project :sources ("heatsink.stl") :unit "m" :max-hole-edges 0)
  (cooling.run project :materials ("../../data/reference-project/aa6061.fsmcdpk")))

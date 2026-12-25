"""Concert tuning and the 14K material card for the bowed assemblies."""
from dataclasses import replace

from elastic_alloy import Alloy as Solid, forms, properties, shielded_effusivity, substitute
from elastic_alloy import yellow_gold as stock


class Alloy(Solid):
    def wire(self, length, diameter, midi, distance):
        try:
            return self.tensioned_rod(length, diameter, 440.*2**((midi-69)/12), distance)
        except ValueError as error:
            raise ValueError(f"Wire at MIDI {midi}: {error}") from error


def yellow_gold():
    return stock(Alloy)


def composed_gold():
    """The same card with the stiffness that its printed composition implies.

    The card's other modulus, 80 GPa, is a generic figure close to that of
    pure gold. This alloy is a third copper by volume. The recital uses this
    one. The other instruments' stored takes were solved with 80 GPa.
    """
    get = properties("gold-14k-px0314")
    return replace(yellow_gold(), young=get("young_modulus_from_composition", "Pa"),
                   poisson=get("poisson_ratio_from_composition", "1"))

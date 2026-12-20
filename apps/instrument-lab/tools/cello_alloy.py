"""Concert tuning and the 14K material card for the bowed assemblies."""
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

"""Energy *estimate* from operation counts. Not a hardware measurement.

Per-operation energies for 32-bit floating point at 45 nm (Horowitz, "Computing's energy problem",
ISSCC 2014): multiply 3.7 pJ, add 0.9 pJ.  A dense layer does multiply-accumulates (MAC = 4.6 pJ);
an event-driven layer only accumulates (AC = 0.9 pJ) because spikes/events are unit-valued.
Memory access and data movement are excluded, and these constants will not match any particular chip.
"""
E_MULT_PJ = 3.7
E_ADD_PJ = 0.9
E_MAC_PJ = E_MULT_PJ + E_ADD_PJ   # 4.6 pJ
E_AC_PJ = E_ADD_PJ                # 0.9 pJ


def dense_energy_pj(macs):
    return macs * E_MAC_PJ


def event_energy_pj(sops):
    return sops * E_AC_PJ

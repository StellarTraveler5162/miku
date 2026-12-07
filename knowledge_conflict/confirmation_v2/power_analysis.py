"""Exact paired-McNemar design sensitivity for two Holm-controlled primary outcomes."""
from math import comb

NET_RISK_DIFFERENCE = 0.25
DISCORDANT_PAIR_RATE = 0.30
FAMILYWISE_ALPHA = 0.05
PRIMARY_ENDPOINTS = 2
TARGET_POWER = 0.80


def exact_mcnemar_p(discordant, gains):
    tail = sum(comb(discordant, k) for k in range(min(gains, discordant-gains)+1))
    return min(1.0, 2 * tail / (2 ** discordant))


def power(n, gain_rate, loss_rate, alpha):
    discordance = gain_rate + loss_rate
    gain_given_discordance = gain_rate / discordance
    total = 0.0
    for d in range(n+1):
        p_d = comb(n, d) * discordance**d * (1-discordance)**(n-d)
        p_sig = sum(comb(d, g) * gain_given_discordance**g *
                    (1-gain_given_discordance)**(d-g)
                    for g in range(d+1)
                    if exact_mcnemar_p(d, g) <= alpha)
        total += p_d * p_sig
    return total


def main():
    alpha_per_primary = FAMILYWISE_ALPHA / PRIMARY_ENDPOINTS
    gain_rate = (DISCORDANT_PAIR_RATE + NET_RISK_DIFFERENCE) / 2
    loss_rate = (DISCORDANT_PAIR_RATE - NET_RISK_DIFFERENCE) / 2
    n = 1
    while power(n, gain_rate, loss_rate, alpha_per_primary) < TARGET_POWER:
        n += 1
    selected_n = 45
    print({"risk_difference": NET_RISK_DIFFERENCE,
           "discordant_pair_rate": DISCORDANT_PAIR_RATE,
           "gain_probability": gain_rate,
           "loss_probability": loss_rate,
           "two_sided_exact_alpha": alpha_per_primary,
           "number_of_primary_endpoints": PRIMARY_ENDPOINTS,
           "target_power": TARGET_POWER,
           "minimum_n": n,
           "minimum_n_power": power(n, gain_rate, loss_rate, alpha_per_primary),
           "selected_n": selected_n,
           "selected_n_power": power(selected_n, gain_rate, loss_rate, alpha_per_primary)})


if __name__ == "__main__":
    main()

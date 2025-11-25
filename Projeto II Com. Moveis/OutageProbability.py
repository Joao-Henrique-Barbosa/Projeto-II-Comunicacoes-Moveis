import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import ncx2


# ---------------------------
# Implementa a função Marcum-Q de primeira ordem
# ---------------------------

def Q1(gamma_th, gamma_s_bar, rice_factor):

    a = np.sqrt(2 * rice_factor)
    b = np.sqrt(2 * (rice_factor + 1) * gamma_th / gamma_s_bar)

    return ncx2.sf(b**2, df=2, nc=a**2)


# ---------------------------
# Gerar betas Rayleigh ou Rice (normalizados E[beta^2]=1)
# ---------------------------
def generate_beta_rayleigh(N):
    sigma = 1 / np.sqrt(2)
    x = np.random.normal(0, sigma, N)
    y = np.random.normal(0, sigma, N)
    return np.sqrt(x**2 + y**2)


def generate_beta_rice(K, N):
    sigma = np.sqrt(1 / (2*(1+K)))
    u = np.sqrt(K/(2*(1+K)))
    x = np.random.normal(u, sigma, N)
    y = np.random.normal(u, sigma, N)
    return np.sqrt(x**2 + y**2)


# ---------------------------
# Implementa as expressões teóricas da probabilidade de outage
# ---------------------------
def Theoretical_OutageProb_rayleigh(gamma_th, gamma_s_bar):

    Pout_rayleigh = 1 - np.exp(-gamma_th / gamma_s_bar)

    return Pout_rayleigh


def Theoretical_OutageProb_rice(gamma_th, gamma_s_bar, rice_factor):

    Pout_rice = 1 - Q1(gamma_th, gamma_s_bar, rice_factor)

    return Pout_rice


# ---------------------------
# Gera valores de SNR instantânea
# ---------------------------

def generate_gamma_s(gamma_s_bar, beta):

    beta2 = beta**2

    gamma_s = gamma_s_bar*beta2

    return gamma_s


# ---------------------------
# Implementa a simulação da Probabilidade de Outage
# ---------------------------
def Simulation_OutageProb(gamma_th_threshold, gamma_s_bar, beta):

    Pout_simu = []

    gamma_s = generate_gamma_s(gamma_s_bar, beta)

    for th in gamma_th_threshold:

        Pout_simu.append(np.sum(gamma_s <= th)/len(gamma_s))

    return Pout_simu


def main(gamma_th_range_db, gamma_s_bar_avg_db, rice_factor, fading='both', N=1000000, points=10):

    colors = ('red', 'green', 'blue')

    gamma_s_bar_avg_db = np.array(gamma_s_bar_avg_db)
    gamma_s_bar_avg = 10**(gamma_s_bar_avg_db/10)

    gamma_th_samples_db = np.linspace(gamma_th_range_db[0], gamma_th_range_db[1], N)
    gamma_th_samples = 10**(gamma_th_samples_db/10)
    
    gamma_th_threshold_db = np.linspace(gamma_th_range_db[0], gamma_th_range_db[1], points)
    gamma_th_threshold = 10**(gamma_th_threshold_db/10)

    plt.figure()

    for i, gamma_s_bar in enumerate(gamma_s_bar_avg):

        beta_rayleigh = generate_beta_rayleigh(N)
        beta_rice = generate_beta_rice(rice_factor, N)        

        if fading == 'rayleigh' or 'both':
            Pout_rayleigh = Theoretical_OutageProb_rayleigh(gamma_th_samples, gamma_s_bar)
            Simulation = Simulation_OutageProb(gamma_th_threshold, gamma_s_bar, beta_rayleigh)

            plt.semilogy(gamma_th_samples_db, Pout_rayleigh, color=colors[i], linewidth=2, clip_on=False, zorder=1)
            plt.scatter(gamma_th_threshold_db, Simulation, marker='+', s=30, color='black', clip_on=False,  zorder=3)

        if fading == 'rice' or 'both':
            Pout_rice = Theoretical_OutageProb_rice(gamma_th_samples, gamma_s_bar, rice_factor)
            Simulation = Simulation_OutageProb(gamma_th_threshold, gamma_s_bar, beta_rice)

            plt.semilogy(gamma_th_samples_db, Pout_rice, color=colors[i], linestyle='--', linewidth=2, clip_on=False, zorder=1)
            plt.scatter(gamma_th_threshold_db, Simulation, marker='+', s=30, color='black', clip_on=False, zorder=3)

        plt.scatter([], [], marker='o', s=30, color=colors[i], label=rf"$\bar{{\gamma_s}} = {gamma_s_bar_avg_db[i]}\,\text{{dB}}$")


    plt.semilogy([], [], color='black', linewidth=2, label='Rayleigh')
    plt.semilogy([], [], color='black', linestyle='--', linewidth=2, label=f'Rice (K={rice_factor})')

    plt.scatter([], [], marker='+', s=30, color='black', label='Simulação')

    plt.grid(True, which="major")
    plt.xlim(gamma_th_range_db[0], gamma_th_range_db[1])
    plt.ylim(None, 1)
    plt.xlabel(r'$\gamma_{\mathrm{th}}$')
    plt.ylabel(r'$P_{\mathrm{out}}$')
    plt.title('Outage Probability')

    plt.legend(loc='lower right')
    plt.show()


main((-30, 30), (-20, 0, 20), 10)

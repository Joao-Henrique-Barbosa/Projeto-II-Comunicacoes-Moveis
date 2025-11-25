import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc


# ---------------------------
# util: qfunc
# ---------------------------
def Q(x):
    return 0.5 * erfc(x / np.sqrt(2))


# ---------------------------
# gera constelação square M-QAM normalizada para Es = 1
# ---------------------------
def gen_mqam_constellation(M, Es):
    m_side = int(np.sqrt(M))

    levels = np.arange(-m_side+1, m_side, 2)
    xv, yv = np.meshgrid(levels, levels)
    const = xv.flatten() + 1j * yv.flatten()

    d = np.sqrt(Es*3/(2*(M-1)))
    # normaliza energia média para 1
    const = const * d

    return const


# ---------------------------
# gera vetor do ruído awgn
# ---------------------------
def generate_awgn_noise(gamma_s, samples):
    # potência do símbolo normalizada: Es = 1
    sigma = np.sqrt(1/(2*gamma_s))
    noise = (np.random.normal(0, sigma, samples) + 1j*np.random.normal(0, sigma, samples))
    return noise


# ---------------------------
# gerar betas Rayleigh (normalizados E[beta^2]=1)
# ---------------------------
def generate_beta_rayleigh(samples):
    sigma = np.sqrt(1/2)
    x = np.random.normal(0, sigma, samples)
    y = np.random.normal(0, sigma, samples)
    return np.sqrt(x**2 + y**2)


# ---------------------------
# gerar símbolos transmitidos
# ---------------------------
def transmited_mqam(const, samples):
    idx_tx = np.random.randint(0, len(const), samples)
    tx = const[idx_tx]

    return tx


# ---------------------------
# calcular símbolos recebidos
# ---------------------------
def received_mqam(tx, noise, beta_fading):

    rx = tx*beta_fading + noise

    return rx


# ---------------------------
# detecta o símbolo recebido a partir do método da verossimilhança
# ---------------------------
def detect_mqam(rx, const, beta_fading):

    diffs = rx[:, None] - (beta_fading[:, None] * const[None, :])   # shape (N, M)
    dist2 = np.abs(diffs)**2
    idx_hat = np.argmin(dist2, axis=1)
    s_hat = const[idx_hat]

    return s_hat


# ---------------------------
# Conta os símbolos errados
# ---------------------------
def count_symbol_errors(tx, s_hat):

    errors = (tx != s_hat)

    n_errors = np.sum(errors)

    return n_errors


# ---------------------------
# implementa as expressões analíticas para a probabilidade de erro de símbolo
# ---------------------------
def SEP_MQAM_AWGN(M, gamma_bar):

    A = (1 - 1/np.sqrt(M))

    Q_argument = np.sqrt(3*np.log2(M)*gamma_bar / (M - 1))

    return 4*A*Q(Q_argument) - 4*(A**2)*Q(Q_argument)**2


def SEP_MQAM_fading(M, gamma_bar):

    A = (np.sqrt(M)-1)/np.sqrt(M)

    Cm = np.sqrt(1.5*gamma_bar/(M-1+1.5*gamma_bar))

    return 2*A*(1-Cm)-A**2*(1-((4/np.pi)*Cm*np.arctan(1/Cm)))


# ---------------------------
# implemeta a simulação da SER
# ---------------------------
def SER_MQAM(const, gamma_s, samples, fading):

    tx = transmited_mqam(const, samples)
    noise = generate_awgn_noise(gamma_s, samples)

    if fading == 'awgn':
        beta_fading = np.ones(samples)

    elif fading == 'rayleigh':
        beta_fading = generate_beta_rayleigh(samples)

    rx_simbols = received_mqam(tx, noise, beta_fading)

    s_hat = detect_mqam(rx_simbols, const, beta_fading)

    n_errors = count_symbol_errors(tx, s_hat)

    ser = n_errors/samples

    return ser


def main(gamma_range, M, Es, fading, N=100000, points=10):

    colors = {
        4: 'blue',
        16: 'red',
        64: 'green'
    }

    gamma_bar_db = np.linspace(gamma_range[0], gamma_range[1], N)
    gammabar = 10**(gamma_bar_db/10)

    gamma_s_db = np.linspace(gamma_range[0], gamma_range[1], points)
    gamma_s = 10**(gamma_s_db/10)

    plt.figure(figsize=(8,5))

    for m in M:

        const = gen_mqam_constellation(m, Es)

        ser = []

        Pe_awgn = SEP_MQAM_AWGN(m, gammabar)
        plt.semilogy(gamma_bar_db, Pe_awgn, '--', color=colors[m], zorder=3)

        Pe_ray = SEP_MQAM_fading(m, gammabar)
        plt.semilogy(gamma_bar_db, Pe_ray, '-', color=colors[m], zorder=3)

        for i, gamma in enumerate(gamma_s):

            if fading == 'awgn':
                samples = int(min(10**5, 1/SEP_MQAM_AWGN(m, gamma)*500))
            elif fading == 'rayleigh':
                samples = int(min(10**5, 1/SEP_MQAM_fading(m, gamma)*500))

            ser.append(SER_MQAM(const, gamma, samples, fading))

        plt.scatter(gamma_s_db, ser, marker='+', s=30, color='black', zorder=3)
        
        plt.scatter([], [], marker='o', s=30, color=colors[m], label=f"Teoria (M = {m})")
    
    plt.semilogy([], [], color='black', linewidth=2, label='Rayleigh')
    plt.semilogy([], [], color='black', linestyle='--', linewidth=2, label=f'AWGN')

    plt.scatter([], [], marker='+', s=30, color='black', label='Simulação')

    plt.grid(True, which='both')
    plt.xlabel(r'$\bar {{\gamma_s}}$ (dB)')
    plt.ylabel('SER')
    plt.legend()
    plt.xlim(gamma_range[0], gamma_range[1])
    plt.ylim(1e-6, 1)
    plt.show()


main((-30, 30), (4, 16, 64), 1, 'rayleigh')

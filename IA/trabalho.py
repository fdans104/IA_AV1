import numpy as np
import matplotlib.pyplot as plt

# ------------------------------
# Funções auxiliares
# ------------------------------

def predicao(X, beta):
    """Predição linear: y_hat = X * beta"""
    return X @ beta

def MQO(X, y):
    """MQO tradicional"""
    return np.linalg.pinv(X.T @ X) @ X.T @ y

def MQO_regularizado(X, y, lamb):
    """MQO regularizado (Tikhonov / Ridge)"""
    N, p = X.shape
    I = np.eye(p)
    I[0,0] = 0  # Não regularizar intercepto
    beta = np.linalg.inv(X.T @ X + lamb * I) @ X.T @ y
    return beta

def media(y):
    """Modelo baseado na média"""
    return np.array([[np.mean(y)], [0]])  # intercepto = média, coeficiente = 0

def estatisticas(rss):
    """Calcula média, desvio padrão, máximo e mínimo"""
    return np.mean(rss), np.std(rss), np.max(rss), np.min(rss)

# ------------------------------
# 1. Carregar e visualizar dados
# ------------------------------

try:
    data = np.loadtxt("aerogerador.dat")
except Exception as e:
    print("Erro ao abrir arquivo:", e)
    exit()

x = data[:,0].reshape(-1,1)  # Velocidade do vento
y = data[:,1].reshape(-1,1)  # Potência gerada
N = x.shape[0]

print(f"Número de amostras: {N}")

# Visualização inicial
plt.figure(figsize=(6,4))
plt.scatter(x, y, c='blue', edgecolor='k')
plt.xlabel("Velocidade do vento (m/s)")
plt.ylabel("Potência gerada (kW)")
plt.title("Aerogerador: Velocidade x Potência")
plt.grid(True)
plt.show()

print("Discussão inicial:")
print("- Relação não-linear entre velocidade do vento e potência gerada")
print("- Modelos que capturam crescimento e saturação são recomendáveis")
print("- Intercepto é importante pois potência pode não ser zero para vento nulo!")


# ------------------------------
# 2. Organizar dados para regressão
# ------------------------------

X = np.hstack([np.ones((N,1)), x])  # Adiciona coluna de 1s para intercepto

# ------------------------------
# 3. Modelos e Monte Carlo
# ------------------------------

R = 500
lambdas = [0, 0.25, 0.5, 0.75, 1]

rss_media = []
rss_MQO = []
rss_reg = {l: [] for l in lambdas}

for r in range(R):
    idx = np.random.permutation(N)
    Xr = X[idx,:]
    yr = y[idx,:]

    # 80% treino, 20% teste
    split = int(0.8 * N)
    X_train, X_test = Xr[:split,:], Xr[split:,:]
    y_train, y_test = yr[:split,:], yr[split:,:]

    # Modelo média
    beta_media = media(y_train)
    y_pred = predicao(X_test, beta_media)
    rss_media.append(np.sum((y_test - y_pred)**2))

    # MQO tradicional
    beta_MQO = MQO(X_train, y_train)
    y_pred = predicao(X_test, beta_MQO)
    rss_MQO.append(np.sum((y_test - y_pred)**2))

    # MQO regularizado
    for lamb in lambdas:
        beta_reg = MQO_regularizado(X_train, y_train, lamb)
        y_pred = predicao(X_test, beta_reg)
        rss_reg[lamb].append(np.sum((y_test - y_pred)**2))

# ------------------------------
# 4. Estatísticas finais
# ------------------------------

print("\nResultados finais (RSS):")
print(f"{'Modelo':35s} {'Média':>10s} {'Desvio':>10s} {'Maior':>10s} {'Menor':>10s}")

# Média
m, s, ma, mi = estatisticas(rss_media)
print(f"{'Média da variável dependente':35s} {m:10.2f} {s:10.2f} {ma:10.2f} {mi:10.2f}")

# MQO tradicional
m, s, ma, mi = estatisticas(rss_MQO)
print(f"{'MQO tradicional':35s} {m:10.2f} {s:10.2f} {ma:10.2f} {mi:10.2f}")

# MQO regularizado
for lamb in lambdas:
    m, s, ma, mi = estatisticas(rss_reg[lamb])
    print(f"{f'MQO regularizado ({lamb})':35s} {m:10.2f} {s:10.2f} {ma:10.2f} {mi:10.2f}")

# ------------------------------
# 5. Gráfico final: linhas de regressão
# ------------------------------

print("Média da variável dependente:", np.mean(y))
print("Média do RSS para MQO tradicional:", np.mean(rss_MQO))
plt.figure(figsize=(6,4))
plt.scatter(x, y, c='lightgray', edgecolor='k', label='Dados')
x_plot = np.linspace(np.min(x), np.max(x), 200).reshape(-1,1)
X_plot = np.hstack([np.ones((x_plot.shape[0],1)), x_plot])

# MQO tradicional
beta_MQO_full = MQO(X, y)
plt.plot(x_plot, predicao(X_plot, beta_MQO_full), c='red', lw=2, label='MQO tradicional')

# MQO regularizado lambda=0.5
beta_reg_full = MQO_regularizado(X, y, 0.5)
plt.plot(x_plot, predicao(X_plot, beta_reg_full), c='blue', lw=2, label='MQO regularizado lambda=0.5')

# Média
beta_media_full = media(y)
plt.plot(x_plot, predicao(X_plot, beta_media_full), c='green', lw=2, label='Média')

plt.xlabel("Velocidade do vento (m/s)")
plt.ylabel("Potência gerada (kW)")
plt.title("Modelos de Regressão - Aerogerador")
plt.legend()
plt.grid(True)
plt.show()

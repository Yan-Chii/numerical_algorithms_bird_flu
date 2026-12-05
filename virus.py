import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def initial(N = 1500):
    y = np.zeros(11)
    y[0] = N -1 #number of not infected
    y[1] = 1.0  #number of infected
    return y

def system_derivatives(t, y, beta, gamma=1.0):
    I = np.sum(y[1:10]) #exclude healthy&immune people
    n_I = beta * y[0] * I #new infected

    dydt = np.zeros(11)
    dydt[0] = -n_I
    dydt[1] = n_I -gamma * y[1]
    dydt[2:10] = y[1:9] * gamma - gamma * y[2:10]   #progressed infected from previous day minus progressed infected from this day
    dydt[10] = gamma * y[9]

    return dydt

def simulate_outbreak(beta, t_end, dt=0.05):
    t_eval = np.arange(0, t_end + dt, dt)
    sol = solve_ivp(system_derivatives, t_span=(0, t_end), y0=initial(), t_eval=t_eval, args=(beta,)) #sol is a two dimensional array where the rows are compartmens and the columns days
    return sol.t, sol.y


def residual(beta_guess):
    t, y_hist = simulate_outbreak(beta_guess, t_end=7.0) #we run the first 7 days of the function
    total_infected=np.sum(y_hist[1:10, -1]) #adds up the newly infected
    return total_infected - 10.0

def estimate_beta():
    beta_opt = brentq(residual, 1e-6, 1e-2) #estimates the value of beta as it is unknown
    return beta_opt

beta=estimate_beta() #test run
#print(f"Estimated beta: {beta:.6e}")

#t_check, y_check = simulate_outbreak(beta, t_end=7.0) #test run
#print(f"{np.sum(y_check[1:10, -1]):.4f}")

t, y_hist = simulate_outbreak(beta, t_end=80.0) #CHANGE TO 7

def plot_result(t, y_hist, beta):
    I_total = np.sum(y_hist[1:10, :], axis=0)
    plt.plot(t, y_hist[0, :], label='Susceptible', color='red')
    plt.plot(t, I_total, label='Infected', color='green')
    plt.plot(t, y_hist[10, :], label='recovered', color='blue')
    plt.ylabel("Number of people")
    plt.xlabel("Time (days)")
    plt.legend()

    plt.scatter([7.0], [10.0], color='black', zorder=5, label='Day 7 calibration (10 infected)')
    plt.figure()
    for i in range(1, 10):
        plt.plot(t, y_hist[i, :], label=f"Day {i}", color='darkgreen')
        plt.xlabel("Time (days)")
        plt.ylabel("Number of infected people")
        plt.legend()
        plt.grid(True, alpha=0.3)
    plt.show()

plot_result(t, y_hist, beta)
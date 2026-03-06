# Team 25 - Differential Evolution & PSO on Eggholder and Hölder Table
# Members:
# - Sohan Varma (SE23UCSE163)
# - N. Tanuj (SE23UCSE125)
# - Mohammed Shahzeb (SE23UCSE197)
# - Chaithanya Naidu (SE23UARI009)

import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

np.random.seed(42)

def eggholder(x, y):
    return -(y + 47) * np.sin(np.sqrt(np.abs(x / 2 + (y + 47)))) - x * np.sin(np.sqrt(np.abs(x - (y + 47))))

def holder_table(x, y):
    return -np.abs(np.sin(x) * np.cos(y) * np.exp(np.abs(1 - np.sqrt(x**2 + y**2) / np.pi)))

def differential_evolution(objective_func, bounds, pop_size, max_gens, F, CR):
    num_dims = len(bounds)
    lower_bounds, upper_bounds = np.asarray(bounds).T
    population = lower_bounds + (upper_bounds - lower_bounds) * np.random.rand(pop_size, num_dims)
    fitness = np.asarray([objective_func(ind[0], ind[1]) for ind in population])
    best_fitness_history, avg_fitness_history = [], []
    for _ in range(max_gens):
        F_val = float(F()) if callable(F) else float(F)
        mutant_vectors = np.empty_like(population)
        for i in range(pop_size):
            idxs = [idx for idx in range(pop_size) if idx != i]
            r1, r2, r3 = np.random.choice(idxs, 3, replace=False)
            mutant_vectors[i] = population[r1] + F_val * (population[r2] - population[r3])
        trial_vectors = np.empty_like(population)
        for i in range(pop_size):
            cross_points = np.random.rand(num_dims) < CR
            if not np.any(cross_points):
                cross_points[np.random.randint(0, num_dims)] = True
            trial_vectors[i] = np.where(cross_points, mutant_vectors[i], population[i])
        trial_vectors = np.clip(trial_vectors, lower_bounds, upper_bounds)
        trial_fitness = np.asarray([objective_func(ind[0], ind[1]) for ind in trial_vectors])
        mask = trial_fitness < fitness
        population[mask] = trial_vectors[mask]
        fitness[mask] = trial_fitness[mask]
        best_fitness_history.append(float(np.min(fitness)))
        avg_fitness_history.append(float(np.mean(fitness)))
    best_idx = int(np.argmin(fitness))
    return population[best_idx].copy(), float(fitness[best_idx]), best_fitness_history, avg_fitness_history

def particle_swarm_optimization(objective_func, bounds, num_particles, max_iter, c1, c2, w=0.7):
    num_dims = len(bounds)
    lower_bounds, upper_bounds = np.asarray(bounds).T
    positions = lower_bounds + (upper_bounds - lower_bounds) * np.random.rand(num_particles, num_dims)
    velocities = np.zeros((num_particles, num_dims))
    personal_best_positions = positions.copy()
    personal_best_fitness = np.asarray([objective_func(p[0], p[1]) for p in positions])
    g_idx = int(np.argmin(personal_best_fitness))
    global_best_position = personal_best_positions[g_idx].copy()
    global_best_fitness = float(personal_best_fitness[g_idx])
    best_fitness_history, avg_fitness_history = [], []
    for _ in range(max_iter):
        r1 = np.random.rand(num_particles, num_dims)
        r2 = np.random.rand(num_particles, num_dims)
        velocities = w*velocities + c1*r1*(personal_best_positions-positions) + c2*r2*(global_best_position-positions)
        positions = np.clip(positions + velocities, lower_bounds, upper_bounds)
        current_fitness = np.asarray([objective_func(p[0], p[1]) for p in positions])
        mask = current_fitness < personal_best_fitness
        personal_best_positions[mask] = positions[mask]
        personal_best_fitness[mask] = current_fitness[mask]
        g_idx = int(np.argmin(personal_best_fitness))
        if personal_best_fitness[g_idx] < global_best_fitness:
            global_best_fitness = float(personal_best_fitness[g_idx])
            global_best_position = personal_best_positions[g_idx].copy()
        best_fitness_history.append(global_best_fitness)
        avg_fitness_history.append(float(np.mean(current_fitness)))
    return global_best_position, global_best_fitness, best_fitness_history, avg_fitness_history

def plot_convergence(best_history, avg_history, title, out_path):
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(best_history, label='Best Fitness')
    plt.plot(avg_history, label='Average Fitness')
    plt.title(title)
    plt.xlabel('Generation/Iteration')
    plt.ylabel('Fitness')
    plt.legend()
    plt.grid(True)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()

def main():
    BASE_DIR = os.path.join(os.getcwd(), "Team25_DE_PSO_Output_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    PLOTS_DIR = os.path.join(BASE_DIR, "plots")
    os.makedirs(PLOTS_DIR, exist_ok=True)

    pop_sizes = [20, 50, 100, 200]
    num_gens = [50, 200]
    CR = 0.8
    F_callable = lambda: np.random.uniform(-2, 2)

    c1, c2 = 2.0, 2.0

    eggholder_bounds = [(-512, 512), (-512, 512)]
    holder_bounds = [(-10, 10), (-10, 10)]

    # Eggholder - DE
    for pop in pop_sizes:
        for gen in num_gens:
            best_sol, best_fit, best_hist, avg_hist = differential_evolution(eggholder, eggholder_bounds, pop, gen, F_callable, CR)
            out = os.path.join(PLOTS_DIR, f"eggholder_de_pop{pop}_gen{gen}.png")
            plot_convergence(best_hist, avg_hist, f"Eggholder DE (Pop={pop}, Gens={gen})", out)
            print(f"DE Eggholder Pop={pop} Gen={gen} -> Best Fit: {best_fit:.6f} @ {best_sol}")

    # Eggholder - PSO
    gbest, gfit, bh, ah = particle_swarm_optimization(eggholder, eggholder_bounds, 50, 200, c1, c2)
    out = os.path.join(PLOTS_DIR, "eggholder_pso_particles50_iter200.png")
    plot_convergence(bh, ah, "Eggholder PSO (Particles=50, Iter=200)", out)
    print(f"PSO Eggholder -> Best Fit: {gfit:.6f} @ {gbest}")

    # Holder - DE
    for pop in pop_sizes:
        for gen in num_gens:
            best_sol, best_fit, best_hist, avg_hist = differential_evolution(holder_table, holder_bounds, pop, gen, F_callable, CR)
            out = os.path.join(PLOTS_DIR, f"holder_de_pop{pop}_gen{gen}.png")
            plot_convergence(best_hist, avg_hist, f"Hölder Table DE (Pop={pop}, Gens={gen})", out)
            print(f"DE Holder Pop={pop} Gen={gen} -> Best Fit: {best_fit:.6f} @ {best_sol}")

    # Holder - PSO
    gbest, gfit, bh, ah = particle_swarm_optimization(holder_table, holder_bounds, 50, 200, c1, c2)
    out = os.path.join(PLOTS_DIR, "holder_pso_particles50_iter200.png")
    plot_convergence(bh, ah, "Hölder Table PSO (Particles=50, Iter=200)", out)
    print(f"PSO Holder -> Best Fit: {gfit:.6f} @ {gbest}")

if __name__ == "__main__":
    main()

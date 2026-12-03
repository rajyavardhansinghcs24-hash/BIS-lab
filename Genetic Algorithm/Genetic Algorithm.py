import random


def fitness(x, y):
    return x**2 + y**2


population_size = int(input("Enter population size: "))
generations = int(input("Enter number of generations: "))
mutation_rate = float(input("Enter mutation rate (0 to 1): "))
lower = float(input("Enter lower bound: "))
upper = float(input("Enter upper bound: "))


population = []

for i in range(population_size):
    x = random.uniform(lower, upper)
    y = random.uniform(lower, upper)
    population.append([x, y])


for generation in range(generations):

    
    population.sort(key=lambda p: fitness(p[0], p[1]))

    
    parent1 = population[0]
    parent2 = population[1]

    new_population = [parent1, parent2]

    
    while len(new_population) < population_size:

        
        child = [
            (parent1[0] + parent2[0]) / 2,
            (parent1[1] + parent2[1]) / 2
        ]

        
        if random.random() < mutation_rate:
            child[0] += random.uniform(-1, 1)
            child[1] += random.uniform(-1, 1)

        new_population.append(child)

    population = new_population


best = min(population, key=lambda p: fitness(p[0], p[1]))

print("\nBest Solution")
print("x =", best[0])
print("y =", best[1])
print("Minimum value =", fitness(best[0], best[1]))
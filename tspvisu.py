import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import random
import math
from IPython.display import HTML

class TSPSimulatedAnnealing:
    def __init__(self, cities, initial_temp=1000, cooling_rate=0.995, min_temp=1):
        """
        Инициализация решателя TSP методом отжига
        
        Args:
            cities: массив координат городов [(x1,y1), (x2,y2), ...]
            initial_temp: начальная температура
            cooling_rate: коэффициент охлаждения
            min_temp: минимальная температура
        """
        self.cities = np.array(cities)
        self.n_cities = len(cities)
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp
        
        # Предвычисляем матрицу расстояний
        self.distance_matrix = self._calculate_distance_matrix()
        
        # История для визуализации
        self.history = {
            'tours': [],
            'costs': [],
            'temperatures': [],
            'accepted': []
        }
        
    def _calculate_distance_matrix(self):
        """Вычисляет матрицу расстояний между всеми парами городов"""
        n = self.n_cities
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):
                dist = np.linalg.norm(self.cities[i] - self.cities[j])
                matrix[i][j] = matrix[j][i] = dist
        return matrix
    
    def calculate_total_distance(self, tour):
        """Вычисляет общую длину маршрута"""
        total = 0
        for i in range(len(tour)):
            total += self.distance_matrix[tour[i-1]][tour[i]]
        return total
    
    def swap_cities(self, tour):
        """Меняет местами два случайных города"""
        new_tour = tour.copy()
        i, j = random.sample(range(self.n_cities), 2)
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        return new_tour
    
    def reverse_segment(self, tour):
        """2-opt: переворачивает случайный сегмент маршрута"""
        new_tour = tour.copy()
        i, j = sorted(random.sample(range(self.n_cities), 2))
        new_tour[i:j+1] = new_tour[i:j+1][::-1]
        return new_tour
    
    def shift_city(self, tour):
        """Перемещает город из одной позиции в другую"""
        new_tour = tour.copy()
        i = random.randint(0, self.n_cities-1)
        j = random.randint(0, self.n_cities-1)
        city = new_tour.pop(i)
        new_tour.insert(j, city)
        return new_tour
    
    def get_neighbor(self, tour):
        """Получает соседнее решение используя случайную операцию"""
        operations = [self.swap_cities, self.reverse_segment, self.shift_city]
        operation = random.choice(operations)
        return operation(tour)
    
    def accept_probability(self, current_cost, new_cost, temperature):
        """Вычисляет вероятность принятия худшего решения"""
        if new_cost < current_cost:
            return 1.0
        return math.exp(-(new_cost - current_cost) / temperature)
    
    def solve(self, max_iterations=10000, save_every=50):
        """
        Основной алгоритм имитации отжига
        
        Args:
            max_iterations: максимальное число итераций
            save_every: сохранять состояние каждые N итераций для визуализации
        """
        # Инициализация
        current_tour = list(range(self.n_cities))
        random.shuffle(current_tour)
        current_cost = self.calculate_total_distance(current_tour)
        
        best_tour = current_tour.copy()
        best_cost = current_cost
        
        temperature = self.initial_temp
        iteration = 0
        
        # Сохраняем начальное состояние
        self.history['tours'].append(current_tour.copy())
        self.history['costs'].append(current_cost)
        self.history['temperatures'].append(temperature)
        self.history['accepted'].append(True)
        
        while temperature > self.min_temp and iteration < max_iterations:
            # Получаем соседнее решение
            new_tour = self.get_neighbor(current_tour)
            new_cost = self.calculate_total_distance(new_tour)
            
            # Решаем, принимать ли новое решение
            if random.random() < self.accept_probability(current_cost, new_cost, temperature):
                current_tour = new_tour
                current_cost = new_cost
                accepted = True
                
                # Обновляем лучшее решение
                if current_cost < best_cost:
                    best_tour = current_tour.copy()
                    best_cost = current_cost
            else:
                accepted = False
            
            # Сохраняем историю для визуализации
            if iteration % save_every == 0:
                self.history['tours'].append(current_tour.copy())
                self.history['costs'].append(current_cost)
                self.history['temperatures'].append(temperature)
                self.history['accepted'].append(accepted)
            
            # Охлаждение
            temperature *= self.cooling_rate
            iteration += 1
        
        self.best_tour = best_tour
        self.best_cost = best_cost
        
        print(f"Итераций выполнено: {iteration}")
        print(f"Лучшая стоимость: {best_cost:.2f}")
        print(f"Конечная температура: {temperature:.4f}")
        
        return best_tour, best_cost
    
    def visualize_solution(self):
        """Визуализирует финальное решение и график сходимости"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # График маршрута
        tour = self.best_tour
        tour_coords = self.cities[tour + [tour[0]]]
        
        ax1.plot(tour_coords[:, 0], tour_coords[:, 1], 'b-', linewidth=2, alpha=0.7)
        ax1.scatter(self.cities[:, 0], self.cities[:, 1], c='red', s=100, zorder=5)
        
        # Нумерация городов
        for i, city in enumerate(self.cities):
            ax1.annotate(str(i), (city[0], city[1]), xytext=(5, 5), 
                        textcoords='offset points', fontsize=9)
        
        ax1.set_title(f'Лучший маршрут (длина: {self.best_cost:.2f})')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.grid(True, alpha=0.3)
        
        # График сходимости
        ax2.plot(self.history['costs'], 'b-', linewidth=1, alpha=0.7)
        ax2.set_title('Сходимость алгоритма')
        ax2.set_xlabel('Сохраненная итерация')
        ax2.set_ylabel('Длина маршрута')
        ax2.grid(True, alpha=0.3)
        
        # Добавляем второй y-axis для температуры
        ax3 = ax2.twinx()
        ax3.plot(self.history['temperatures'], 'r-', linewidth=1, alpha=0.5)
        ax3.set_ylabel('Температура', color='r')
        ax3.tick_params(axis='y', labelcolor='r')
        
        plt.tight_layout()
        plt.show()
    
    def animate_optimization(self, interval=100, save_as=None):
        """
        Анимирует процесс оптимизации
        
        Args:
            interval: интервал между кадрами в мс
            save_as: имя файла для сохранения анимации (опционально)
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Инициализация графиков
        line, = ax1.plot([], [], 'b-', linewidth=2, alpha=0.7)
        points = ax1.scatter(self.cities[:, 0], self.cities[:, 1], 
                           c='red', s=100, zorder=5)
        
        cost_line, = ax2.plot([], [], 'b-', linewidth=1)
        temp_line_ax3 = ax2.twinx()
        temp_line, = temp_line_ax3.plot([], [], 'r-', linewidth=1, alpha=0.5)
        
        # Настройка осей
        ax1.set_xlim(self.cities[:, 0].min() - 1, self.cities[:, 0].max() + 1)
        ax1.set_ylim(self.cities[:, 1].min() - 1, self.cities[:, 1].max() + 1)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlim(0, len(self.history['costs']))
        ax2.set_ylim(min(self.history['costs']) * 0.9, 
                     max(self.history['costs']) * 1.1)
        ax2.set_xlabel('Итерация')
        ax2.set_ylabel('Длина маршрута')
        ax2.grid(True, alpha=0.3)
        
        temp_line_ax3.set_ylim(0, self.initial_temp * 1.1)
        temp_line_ax3.set_ylabel('Температура', color='r')
        temp_line_ax3.tick_params(axis='y', labelcolor='r')
        
        def init():
            line.set_data([], [])
            cost_line.set_data([], [])
            temp_line.set_data([], [])
            return line, cost_line, temp_line
        
        def animate(frame):
            if frame < len(self.history['tours']):
                # Обновляем маршрут
                tour = self.history['tours'][frame]
                tour_coords = self.cities[tour + [tour[0]]]
                line.set_data(tour_coords[:, 0], tour_coords[:, 1])
                
                # Обновляем график сходимости
                cost_line.set_data(range(frame + 1), self.history['costs'][:frame + 1])
                temp_line.set_data(range(frame + 1), self.history['temperatures'][:frame + 1])
                
                # Обновляем заголовок
                ax1.set_title(f'Итерация {frame * 50}, Длина: {self.history["costs"][frame]:.2f}, '
                            f'T: {self.history["temperatures"][frame]:.1f}')
            
            return line, cost_line, temp_line
        
        anim = FuncAnimation(fig, animate, init_func=init, 
                           frames=len(self.history['tours']), 
                           interval=interval, blit=True, repeat=True)
        
        if save_as:
            anim.save(save_as, writer='pillow')
        
        plt.show()
        return anim


# Пример использования
def generate_random_cities(n_cities, seed=42):
    """Генерирует случайные города"""
    np.random.seed(seed)
    return np.random.rand(n_cities, 2) * 100

def generate_circle_cities(n_cities):
    """Генерирует города по кругу (для тестирования)"""
    angles = np.linspace(0, 2*np.pi, n_cities, endpoint=False)
    cities = np.column_stack([50 + 30*np.cos(angles), 50 + 30*np.sin(angles)])
    return cities

# Основной код
if __name__ == "__main__":
    # Генерируем тестовый набор городов
    n_cities = 30
    cities = generate_random_cities(n_cities, seed=42)
    # Альтернатива: cities = generate_circle_cities(n_cities)
    
    # Создаем и запускаем решатель
    tsp_solver = TSPSimulatedAnnealing(
        cities=cities,
        initial_temp=1000,
        cooling_rate=0.995,
        min_temp=0.1
    )
    
    print("Решение задачи коммивояжера методом имитации отжига")
    print("=" * 50)
    print(f"Количество городов: {n_cities}")
    print(f"Начальная температура: {tsp_solver.initial_temp}")
    print(f"Коэффициент охлаждения: {tsp_solver.cooling_rate}")
    print()
    
    # Решаем задачу
    best_tour, best_cost = tsp_solver.solve(max_iterations=10000, save_every=50)
    
    print(f"\nЛучший маршрут: {best_tour}")
    
    # Визуализация результата
    tsp_solver.visualize_solution()
    
    # Анимация процесса оптимизации (раскомментируйте для просмотра)
    # anim = tsp_solver.animate_optimization(interval=50)
    
    # Дополнительная статистика
    print("\nСтатистика оптимизации:")
    print(f"Начальная длина маршрута: {tsp_solver.history['costs'][0]:.2f}")
    print(f"Финальная длина маршрута: {best_cost:.2f}")
    print(f"Улучшение: {(1 - best_cost/tsp_solver.history['costs'][0]) * 100:.1f}%")
    print(f"Всего сохраненных состояний: {len(tsp_solver.history['costs'])}")

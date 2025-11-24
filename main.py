import time
from typing import List, Tuple
from copy import deepcopy
import random
import numpy as np


class SudokuSolver:
    def __init__(self):
        self.size = 9
        self.box_size = 3
        self.fixed_cells = set()  # the cells that must be un touched between generations

# i prefer backtrack for creating because its simple and fast and i had a project with js (links are in README.md) so i can easily implement that
    def create_complete_sudoku(self) -> np.ndarray:
        """Create a complete and valid sudoku board (backtracking)."""
        board = np.zeros((9, 9), dtype=int)  # 9*9 cells filled with zero.

        def is_valid(board, row, col, num):
            if num in board[row]:
                return False
            if num in board[:, col]:
                return False
            br, bc = 3 * (row // 3), 3 * (col // 3)  # checks the cube (3*3)
            if num in board[br:br+3, bc:bc+3]:
                return False
            return True

        def fill_board(board):
            for i in range(9):
                for j in range(9):
                    if board[i, j] == 0:  # if its pre-filled skip
                        nums = list(range(1, 10))
                        random.shuffle(nums)
                        for n in nums:
                            if is_valid(board, i, j, n):
                                board[i, j] = n
                                if fill_board(board):
                                    return True
                                board[i, j] = 0
                        return False
            return True

        fill_board(board)
        return board

# in that project i mentioned before i create a valid sudoku first and the removing k cells(fill with 0) this k variable create for us difficulty level for sudoku
    def create_puzzle(self, difficulty=0.4) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sudoku puzzle by removing cells.
        difficulty = fraction of cells that remain filled.
        """
        # this and self are same this is a keyword in ts and js and self in py for pointing to current class we are.
        complete_board = self.create_complete_sudoku()
        puzzle = complete_board.copy()

        # cells to remove = 81 * (1 - difficulty)
        cells_to_remove = int(81 * (1 - difficulty))
        positions = [(i, j) for i in range(9) for j in range(9)]
        random.shuffle(positions)
        for k in range(cells_to_remove):
            r, c = positions[k]
            puzzle[r, c] = 0

        self.fixed_cells = {(i, j) for i in range(9)
                            for j in range(9) if puzzle[i, j] != 0}

        print(
            f"Initial puzzle with {len(self.fixed_cells)} filled cells ({len(self.fixed_cells)/81*100:.1f}%):")
        self.print_board(puzzle)
        return puzzle, complete_board

# this method created with help of claud sonnet 4.5 for formatting the board in a prettier format.
    def print_board(self, board: np.ndarray):
        print("\n╔═══════╤═══════╤═══════╗")
        for i in range(9):
            if i > 0 and i % 3 == 0:
                print("╟───────┼───────┼───────╢")
            row_str = "║ "
            for j in range(9):
                if board[i, j] == 0:
                    row_str += ". "
                else:
                    row_str += f"{board[i, j]} "
                if (j + 1) % 3 == 0:
                    row_str += "│ " if j < 8 else "║"
            print(row_str)
        print("╚═══════╧═══════╧═══════╝\n")

# row by row format as you mentioned in HW2
    def print_board_rows(self, board: np.ndarray):
        print("\n" + "="*60)
        print("SOLUTION - ROW BY ROW FORMAT:")
        print("="*60)
        for i in range(9):
            # join the array values with the preferred separator here ","
            row_values = ", ".join([str(board[i, j]) for j in range(9)])
            print(f"Row#{i+1}: {row_values}")
        print("="*60 + "\n")

# the stop condition is the fitness(and the number of gen). when all of samples gathered together without any conflicts it means the fitness is 1 now.
# in every generation we gonna increase the fitness values more fitness means less conflict and less conflicts means we have more happy we are
    def calculate_fitness(self, board: np.ndarray) -> int:
        """
        Return fitness where higher is better max rate is 1. Maximum fitness value is 243 (9 rows + 9 cols + 9 boxes all perfect).
        We treat zeros as conflicts (so solved board must have no zeros).
        """
        conflicts = 0

        # Rows
        for i in range(9):
            row = list(board[i, :])
            # easily count the zeros in every rows -> we treat with zeros as conflicts
            zeros = row.count(0)
            unique_nonzero = len(set(x for x in row if x != 0))
            conflicts += zeros + (9 - zeros - unique_nonzero)

        # Columns
        for j in range(9):
            col = list(board[:, j])
            zeros = col.count(0)
            unique_nonzero = len(set(x for x in col if x != 0))
            conflicts += zeros + (9 - zeros - unique_nonzero)

        # Boxes
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = list(board[br:br+3, bc:bc+3].flatten())
                zeros = box.count(0)
                unique_nonzero = len(set(x for x in box if x != 0))
                conflicts += zeros + (9 - zeros - unique_nonzero)
# this 243 is fixed for 9*9 board if we gonna solve 16*16 board (giant sudoku formally we must increase that)
        fitness = 243 - conflicts
        return fitness

    def is_valid_sudoku(self, board: np.ndarray) -> bool:
        for i in range(9):
            row = board[i, :]
            # check if 0 available in row or length of set of that row lower than 9 return false
            # set removes duplicates numbers
            if 0 in row or len(set(row)) != 9:
                return False
        for j in range(9):
            col = board[:, j]
            if 0 in col or len(set(col)) != 9:
                return False
            # same as row and col for cube
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = board[br:br+3, bc:bc+3].flatten()
                if 0 in box or len(set(box)) != 9:
                    return False
        return True

    def initialize_population(self, puzzle: np.ndarray, pop_size: int) -> List[np.ndarray]:
        """Fill each 3x3 box with missing numbers (so boxes are complete from start)."""
        population = []
        for _ in range(pop_size):
            ind = puzzle.copy()
            for br in range(0, 9, 3):
                for bc in range(0, 9, 3):
                    box = ind[br:br+3, bc:bc+3]
                    existing = set(box.flatten()) - {0}
                    missing = list(set(range(1, 10)) - existing)
                    random.shuffle(missing)
                    m_idx = 0
                    for i in range(br, br+3):
                        for j in range(bc, bc+3):
                            if ind[i, j] == 0:
                                ind[i, j] = missing[m_idx]
                                m_idx += 1
            population.append(ind)
        return population

    def selection(self, population: List[np.ndarray], fitnesses: List[int],
                  tournament_size: int = 5) -> np.ndarray:
        """Tournament selection (safe when tournament_size > population)."""
        k = min(tournament_size, len(population))
        chosen = random.sample(list(zip(population, fitnesses)), k)
        winner = max(chosen, key=lambda x: x[1])
        return winner[0].copy()

    def repair_box(self, individual: np.ndarray, br: int, bc: int):
        """
        Ensure the 3x3 box contains numbers 1..9 exactly once by replacing duplicates (excluding fixed cells)
        with missing numbers in that box.
        """
        box = individual[br:br+3, bc:bc+3].flatten()
        counts = {}
        for idx, val in enumerate(box):
            counts.setdefault(val, []).append(idx)

        present = set(x for x in box if x != 0)
        missing = [n for n in range(1, 10) if n not in present]

        # find duplicates (value appears >1) among non-fixed positions and replace extras with missing numbers
        extras_positions = []
        for val, idxs in counts.items():
            if val == 0:
                # zeros should be filled by missing numbers
                for idx in idxs:
                    extras_positions.append(idx)
            elif len(idxs) > 1:
                # keep one occurrence (prefer fixed one), others become extras if not fixed
                # convert box idx to board coords
                fixed_kept = False
                for idx in idxs:
                    i = br + (idx // 3)
                    j = bc + (idx % 3)
                    if (i, j) in self.fixed_cells:
                        fixed_kept = True
                        break
                kept_once = False
                for idx in idxs:
                    i = br + (idx // 3)
                    j = bc + (idx % 3)
                    if not kept_once and (i, j) in self.fixed_cells:
                        kept_once = True
                        continue
                    if not kept_once:
                        # keep the first occurrence
                        kept_once = True
                        continue
                    # other occurrences are extras if not fixed
                    if (i, j) not in self.fixed_cells:
                        extras_positions.append(idx)

        random.shuffle(missing)
        # fill extras_positions with missing numbers
        for pos_idx, val in zip(extras_positions, missing):
            i = br + (pos_idx // 3)
            j = bc + (pos_idx % 3)
            individual[i, j] = val

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Crossover by swapping random subset of boxes, then repair boxes to enforce box uniqueness."""
        child1 = parent1.copy()
        child2 = parent2.copy()

        boxes = [(i, j) for i in range(0, 9, 3) for j in range(0, 9, 3)]
        num_boxes_to_swap = random.randint(1, 4)
        to_swap = random.sample(boxes, num_boxes_to_swap)

        for br, bc in to_swap:
            temp = child1[br:br+3, bc:bc+3].copy()
            child1[br:br+3, bc:bc+3] = child2[br:br+3, bc:bc+3]
            child2[br:br+3, bc:bc+3] = temp

        # restore fixed cells
        for (i, j) in self.fixed_cells:
            child1[i, j] = parent1[i, j]
            child2[i, j] = parent2[i, j]

        # Repair boxes to ensure each box has 1..9 exactly once
        for br, bc in boxes:
            self.repair_box(child1, br, bc)
            self.repair_box(child2, br, bc)

        return child1, child2

    def mutate(self, individual: np.ndarray, mutation_rate: float = 0.3) -> np.ndarray:
        """Swap two non-fixed cells inside a randomly chosen box (preserves box composition)."""
        mutated = individual.copy()
        if random.random() < mutation_rate:
            # its the first cell of the cube rows row-col
            # 0-0 first cube
            # 0-3 seconde cube and ... 6-6 last cube
            br = random.choice([0, 3, 6])
            bc = random.choice([0, 3, 6])
            non_fixed = []
            for i in range(br, br+3):
                for j in range(bc, bc+3):
                    if (i, j) not in self.fixed_cells:
                        non_fixed.append((i, j))
            if len(non_fixed) >= 2:
                a, b = random.sample(non_fixed, 2)
                mutated[a], mutated[b] = mutated[b], mutated[a]
        return mutated

    def solve_with_genetic_algorithm(self, puzzle: np.ndarray,
                                     pop_size: int = 300,
                                     max_generations: int = 5000,
                                     elite_size: int = 30,
                                     mutation_rate: float = 0.4) -> np.ndarray:
        """Solve sudoku using a GA with repairs and safer operators."""
        print(f"Starting Genetic Algorithm...")
        print(
            f"Population: {pop_size}, Generations: {max_generations}, Elite: {elite_size}")
        print(f"Mutation Rate: {mutation_rate}\n")

        population = self.initialize_population(puzzle, pop_size)

        best_fitness_ever = -1
        best_individual_ever = None
        generations_without_improvement = 0

# continue to the specific limit iof generations ex 1000th generations
        for generation in range(max_generations):
            fitnesses = [self.calculate_fitness(ind) for ind in population]
            max_idx = int(np.argmax(fitnesses))
            max_fit = fitnesses[max_idx]

            if max_fit > best_fitness_ever:
                best_fitness_ever = max_fit
                best_individual_ever = population[max_idx].copy()
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1

            if generation % 100 == 0 or generation < 10:
                conflicts = 243 - max_fit
                print(
                    f"Generation {generation:4d} => Best Fitness = {max_fit}/243 | {max_fit/243:.5f} | Conflicts: {conflicts}")
# or reaching the maximum fitness we have
            if max_fit == 243:
                print(f"\nSudoku solved at generation {generation}!")
                return population[max_idx]
# or 500 gens without any improvement (local minimum)
            if generations_without_improvement > 500:
                print(
                    f"\nNo improvement in last {generations_without_improvement} generations. Stopping early.")
                break

            # produce next generation
            new_pop = []
            sorted_idx = np.argsort(fitnesses)[::-1]

            # elitism
            for i in range(min(elite_size, len(population))):
                new_pop.append(population[sorted_idx[i]].copy())

            # fill rest
            while len(new_pop) < pop_size:
                parent1 = self.selection(population, fitnesses)
                parent2 = self.selection(population, fitnesses)
                child1, child2 = self.crossover(parent1, parent2)
                child1 = self.mutate(child1, mutation_rate)
                child2 = self.mutate(child2, mutation_rate)
                new_pop.append(child1)
                if len(new_pop) < pop_size:
                    new_pop.append(child2)

            population = new_pop

        print(
            f"\nAlgorithm stopped. Best fitness achieved: {best_fitness_ever}/243")
        return best_individual_ever

# validate the table after that solved with GA
    def validate_solution(self, board: np.ndarray, puzzle: np.ndarray) -> dict:
        """Validate the solution thoroughly."""
        print("\n" + "="*60)
        print("SUDOKU SOLUTION VALIDATION")
        print("="*60)
        # whit this objet i can say witch rows or cols or cubes has conflicts
        results = {'is_valid': True, 'errors': []}

        # Fixed cells
        # if any fixed cell moved return error
        for i, j in self.fixed_cells:
            if board[i, j] != puzzle[i, j]:
                results['errors'].append(f"Fixed cell at ({i},{j}) changed.")
                results['is_valid'] = False

        # rows
        for i in range(9):
            row = board[i, :]
            if 0 in row or len(set(row)) != 9:
                results['errors'].append(f"Row {i+1} invalid: {row.tolist()}")
                results['is_valid'] = False

        # cols
        for j in range(9):
            col = board[:, j]
            if 0 in col or len(set(col)) != 9:
                results['errors'].append(f"Col {j+1} invalid: {col.tolist()}")
                results['is_valid'] = False

        # boxes
        box_num = 1
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = board[br:br+3, bc:bc+3].flatten()
                if 0 in box or len(set(box)) != 9:
                    results['errors'].append(
                        f"Box {box_num} invalid: {box.tolist()}")
                    results['is_valid'] = False
                box_num += 1

        if results['is_valid']:
            print("VALIDATION PASSED - SUDOKU IS CORRECT")
        else:
            print("VALIDATION FAILED")
            for e in results['errors']:
                print(" -", e)
        print("="*60 + "\n")
        return results

# print results for all above functions and calculate time taken
    def solve(self):
        print("\n" + "="*60)
        print("SUDOKU SOLVER USING EVOLUTIONARY ALGORITHM")
        print("="*60 + "\n")

        print("Step 1: Creating initial puzzle...")
        puzzle, solution = self.create_puzzle(difficulty=0.4)

        print("\nStep 2: Solving with Genetic Algorithm...")
        start_time = time.time()
        solved_board = self.solve_with_genetic_algorithm(
            puzzle,
            pop_size=300,
            max_generations=3000,
            elite_size=30,
            mutation_rate=0.4
        )
        end_time = time.time()

        if solved_board is None:
            print(
                "\nNo candidate solution returned by GA. Returning best found (may be invalid).")
            # in case nothing found, create a fallback (best_individual_ever handled in GA return)
            solved_board = puzzle.copy()

        print("\n" + "="*60)
        print("FINAL SOLUTION (best candidate)")
        print("="*60)
        self.print_board(solved_board)
        self.print_board_rows(solved_board)

        print(f"Time taken: {end_time - start_time:.2f} seconds\n")

        validation_results = self.validate_solution(solved_board, puzzle)
        return solved_board, validation_results


def main():
    random.seed(42)
    np.random.seed(42)
    solver = SudokuSolver()
    solved_board, validation = solver.solve()
    if validation['is_valid']:
        print(
            "\n SUCCESS! The sudoku has been solved correctly using Evolutionary Algorithm!")
    else:
        print("\n  WARNING! The solution may not be completely correct.")
        print("   Try running again or adjusting algorithm parameters (pop_size, mutation_rate, elite_size).")


# added this so the codes run when you hit the run button or python3 main.py
if __name__ == "__main__":
    main()

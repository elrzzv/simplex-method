#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <limits>
#include <sstream>
#include <fstream>
#include <string>

using namespace std;
constexpr int MAX_ITERATIONS = 1000;
constexpr double EPS = 1e-6;

// Class for solving systems of linear equations
class LinearSystemSolver {
public:
    // Gauss method for solving SLE
    static vector<double> solveGauss(vector<vector<double> > A, vector<double> b) {
        int n = A.size();

        // Forward elimination
        for (int i = 0; i < n; i++) {
            // Find pivot element
            int maxRow = i;
            for (int k = i + 1; k < n; k++) {
                if (abs(A[k][i]) > abs(A[maxRow][i])) {
                    maxRow = k;
                }
            }

            // Swap rows
            swap(A[i], A[maxRow]);
            swap(b[i], b[maxRow]);

            // Check for singularity
            if (abs(A[i][i]) < 1e-10) {
                throw runtime_error("Matrix is singular");
            }

            // Triangularization
            for (int k = i + 1; k < n; k++) {
                double factor = A[k][i] / A[i][i];
                for (int j = i; j < n; j++) {
                    A[k][j] -= factor * A[i][j];
                }
                b[k] -= factor * b[i];
            }
        }

        // Back substitution
        vector<double> x(n);
        for (int i = n - 1; i >= 0; i--) {
            x[i] = b[i];
            for (int j = i + 1; j < n; j++) {
                x[i] -= A[i][j] * x[j];
            }
            x[i] /= A[i][i];
        }

        return x;
    }
};

// Class for storing linear programming problem
class LinearProgrammingProblem {
public:
    enum ProblemType { MAXIMIZATION, MINIMIZATION };

    enum FormType { GENERAL, CANONICAL, SYMMETRIC };

    string name;
    ProblemType type;
    vector<double> c; // Objective function coefficients
    vector<vector<double> > A; // Constraint matrix
    vector<double> b; // Right-hand sides
    vector<string> signs; // Constraint signs (=, <=, >=)
    vector<bool> nonNegative; // Variable sign restrictions
    vector<string> varNames; // Variable names (x1, x2, ... or y1, y2, ...)

    LinearProgrammingProblem(const string &name, ProblemType type)
        : name(name), type(type) {
    }

    LinearProgrammingProblem() = default;

    // Set variable names (x for primal, y for dual)
    void setVariableNames(bool isDual = false) {
        varNames.clear();
        char prefix = isDual ? 'y' : 'x';
        for (size_t i = 0; i < c.size(); i++) {
            varNames.push_back(string(1, prefix) + to_string(i + 1));
        }
    }

    // Print problem in specified form
    void printCompact(const int formType) const {
        cout << (type == MAXIMIZATION ? "max" : "min") << " ";
        if (!varNames.empty() && varNames[0][0] == 'y') {
            cout << "G = ";
        } else {
            cout << "F = ";
        }

        // Print objective function
        for (size_t i = 0; i < c.size(); i++) {
            if (i > 0 && c[i] >= 0) cout << " + ";
            else if (c[i] < 0) cout << " - ";
            cout << abs(c[i]) << "*" << (varNames.empty() ? "x" + to_string(i + 1) : varNames[i]);
        }
        cout << endl;

        // Print constraints
        for (size_t i = 0; i < A.size(); i++) {
            cout << "  ";
            for (size_t j = 0; j < A[i].size(); j++) {
                if (j > 0 && A[i][j] >= 0) cout << " + ";
                else if (A[i][j] < 0) cout << " - ";
                cout << abs(A[i][j]) << "*" << (varNames.empty() ? "x" + to_string(j + 1) : varNames[j]);
            }

            if (formType == GENERAL) {
                cout << " " << signs[i] << " ";
            } else if (formType == CANONICAL) {
                cout << " = ";
            } else {
                // SYMMETRIC
                cout << " >= ";
            }

            cout << b[i] << endl;
        }

        // Print variable sign conditions
        if (!nonNegative.empty()) {
            cout << "  Sign conditions: ";
            for (size_t i = 0; i < nonNegative.size(); i++) {
                string varName = varNames.empty() ? "x" + to_string(i + 1) : varNames[i];
                cout << varName << (nonNegative[i] ? " >= 0" : " - free");
                if (i < nonNegative.size() - 1) cout << ", ";
            }
            cout << endl;
        }
    }

// Get dual problem (with y variables)
LinearProgrammingProblem getDual() const {
        LinearProgrammingProblem dual("Dual problem",
                                      (type == MAXIMIZATION) ? MINIMIZATION : MAXIMIZATION);

        // Основные преобразования: транспонирование
        dual.c = b; // Коэффициенты в целевой функции двойственной = правые части прямой
        dual.b = c; // Правые части двойственной = коэффициенты целевой функции прямой

        // Транспонируем матрицу A
        if (!A.empty() && !A[0].empty()) {
            int m = A.size();
            int n = A[0].size();
            dual.A.resize(n, vector<double>(m));
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    dual.A[j][i] = A[i][j];
                }
            }
        }

        // Инициализируем массивы для двойственной задачи
        dual.signs.resize(dual.A.size()); // Для ограничений двойственной
        dual.nonNegative.resize(dual.A[0].size()); // Для переменных двойственной


        // Правила для переменных двойственной задачи (yi):
        for (size_t i = 0; i < signs.size(); i++) {
            if (type == MAXIMIZATION) {
                // Для задачи максимизации:
                if (signs[i] == "<=") {
                    dual.nonNegative[i] = true; // yi ≥ 0
                } else if (signs[i] == "=") {
                    dual.nonNegative[i] = false; // yi - свободная
                } else if (signs[i] == ">=") {
                    dual.nonNegative[i] = false; // yi ≤ 0 (но мы не поддерживаем ≤ 0, оставляем свободной)
                    // На практике для yi ≤ 0 нужно было бы делать замену yi = -yi', yi' ≥ 0
                }
            } else {
                // Для задачи минимизации:
                if (signs[i] == ">=") {
                    dual.nonNegative[i] = true; // yi ≥ 0
                } else if (signs[i] == "=") {
                    dual.nonNegative[i] = false; // yi - свободная
                } else if (signs[i] == "<=") {
                    dual.nonNegative[i] = false; // yi ≤ 0
                }
            }
        }

        // Правила для ограничений двойственной задачи:
        for (size_t j = 0; j < nonNegative.size(); j++) {
            if (type == MAXIMIZATION) {
                // Для задачи максимизации:
                if (nonNegative[j]) {
                    dual.signs[j] = ">="; // Если xj ≥ 0, то ∑aij*yi ≥ cj
                } else {
                    dual.signs[j] = "="; // Если xj свободная, то ∑aij*yi = cj
                }
            } else {
                // Для задачи минимизации:
                if (nonNegative[j]) {
                    dual.signs[j] = "<="; // Если xj ≥ 0, то ∑aij*yi ≤ cj
                } else {
                    dual.signs[j] = "="; // Если xj свободная, то ∑aij*yi = cj
                }
            }
        }

        // Устанавливаем имена переменных для двойственной
        dual.setVariableNames(true);

        return dual;
    }

    // Convert to canonical form (WITH splitting free variables)
    LinearProgrammingProblem toCanonical() {
        // Step 0.1 (minimization):
        if (this->type == MAXIMIZATION) {
            for (size_t i = 0; i < varNames.size(); i++) {
                (this->c)[i] *= -1;
            }
            this->type = MINIMIZATION;
        }

        // Step 0.2 (>=):
        for (int i = 0; i < this->signs.size(); i++) {
            if (this->signs[i] == "<=") {
                for (int j = 0; j < A[0].size(); j++) {
                    A[i][j] *= -1;
                }
            }
        }

        // Step 1: Split free variables first
        LinearProgrammingProblem noFree = this->splitFreeVariables();

        LinearProgrammingProblem canonical("Canonical form", noFree.type);
        canonical.c = noFree.c;

        int m = noFree.A.size();
        int n = noFree.c.size(); // n already includes split variables
        int slackCount = 0;
        int surplusCount = 0;

        // Count needed slack/surplus variables (only for inequality constraints)
        for (const string &sign: noFree.signs) {
            if (sign == "<=") slackCount++;
            if (sign == ">=") surplusCount++;
        }

        int totalVars = n + slackCount + surplusCount;
        canonical.A.resize(m, vector<double>(totalVars, 0));
        canonical.b = noFree.b;
        canonical.signs = vector<string>(m, "=");

        int slackIdx = 0;
        int surplusIdx = 0;

        for (int i = 0; i < m; i++) {
            // Copy original coefficients (including split variables)
            for (int j = 0; j < n; j++) {
                canonical.A[i][j] = noFree.A[i][j];
            }

            // Add slack/surplus variables for inequality constraints
            if (noFree.signs[i] == "<=") {
                canonical.A[i][n + slackIdx] = 1; // Slack variable
                slackIdx++;
            } else if (noFree.signs[i] == ">=") {
                canonical.A[i][n + slackCount + surplusIdx] = -1; // Surplus variable
                surplusIdx++;
            }
            // For "=" constraints: no additional variables needed
        }

        // Extend objective function with zeros for additional variables
        canonical.c.resize(totalVars, 0);

        // All variables in canonical form are non-negative
        canonical.nonNegative.resize(totalVars, true);

        // Set variable names
        canonical.varNames = noFree.varNames; // Keep names from split variables

        // Add names for slack/surplus variables as s1, s2, ...
        for (int i = 1; i <= slackCount + surplusCount; i++) {
            canonical.varNames.push_back("s" + to_string(i));
        }

        return canonical;
    }

    // Convert to symmetric form (all >= for minimization, all <= for maximization)
    LinearProgrammingProblem toSymmetric() const {
        // First split free variables
        LinearProgrammingProblem noFree = this->splitFreeVariables();

        // Count how many constraints will be after converting equalities
        int newM = 0;
        for (const string &sign: noFree.signs) {
            if (sign == "=") {
                newM += 2; // Each equality becomes two inequalities
            } else {
                newM += 1; // Inequalities stay as is
            }
        }

        LinearProgrammingProblem symmetric("Symmetric form", noFree.type);
        symmetric.c = noFree.c;
        symmetric.A.resize(newM, vector<double>(noFree.c.size(), 0));
        symmetric.b.resize(newM);
        symmetric.signs = vector<string>(newM, ">="); // For minimization, all >=
        symmetric.nonNegative = vector<bool>(noFree.c.size(), true); // All variables non-negative
        symmetric.varNames = noFree.varNames;

        int rowIdx = 0;
        for (size_t i = 0; i < noFree.signs.size(); i++) {
            if (noFree.signs[i] == "=") {
                // Equality: A*x = b becomes two inequalities:
                // 1) A*x ≥ b
                // 2) -A*x ≥ -b (which is A*x ≤ b)

                // First: A*x ≥ b
                for (size_t j = 0; j < noFree.c.size(); j++) {
                    symmetric.A[rowIdx][j] = noFree.A[i][j];
                }
                symmetric.b[rowIdx] = noFree.b[i];
                rowIdx++;

                // Second: -A*x ≥ -b
                for (size_t j = 0; j < noFree.c.size(); j++) {
                    symmetric.A[rowIdx][j] = -noFree.A[i][j];
                }
                symmetric.b[rowIdx] = -noFree.b[i];
                rowIdx++;
            } else if (noFree.signs[i] == ">=") {
                // Already in correct form for minimization
                for (size_t j = 0; j < noFree.c.size(); j++) {
                    symmetric.A[rowIdx][j] = noFree.A[i][j];
                }
                symmetric.b[rowIdx] = noFree.b[i];
                rowIdx++;
            } else if (noFree.signs[i] == "<=") {
                // For minimization (all >=), need to multiply by -1
                for (size_t j = 0; j < noFree.c.size(); j++) {
                    symmetric.A[rowIdx][j] = -noFree.A[i][j];
                }
                symmetric.b[rowIdx] = -noFree.b[i];
                rowIdx++;
            }
        }

        return symmetric;
    }

    // Convert free variables to non-negative by splitting into ui and vi
    LinearProgrammingProblem splitFreeVariables() const {
        LinearProgrammingProblem transformed(name + " (free vars split)", type);

        int n = c.size();

        transformed.c.clear();
        transformed.A.resize(A.size());
        transformed.b = b;
        transformed.signs = signs;
        transformed.nonNegative.clear();
        transformed.varNames.clear();

        // For each original variable
        for (int i = 0; i < n; i++) {
            if (nonNegative[i]) {
                // Regular non-negative variable - keep original name
                transformed.c.push_back(c[i]);
                transformed.nonNegative.push_back(true);
                transformed.varNames.push_back("x" + to_string(i + 1));

                for (size_t row = 0; row < A.size(); row++) {
                    if (transformed.A[row].size() < transformed.c.size()) {
                        transformed.A[row].resize(transformed.c.size(), 0);
                    }
                    transformed.A[row][transformed.c.size() - 1] = A[row][i];
                }
            } else {
                // Free variable: split into ui and vi (xi = ui - vi, ui≥0, vi≥0)
                transformed.c.push_back(c[i]); // ui coefficient = original c
                transformed.c.push_back(-c[i]); // vi coefficient = -original c

                transformed.nonNegative.push_back(true); // ui ≥ 0
                transformed.nonNegative.push_back(true); // vi ≥ 0

                transformed.varNames.push_back("u" + to_string(i + 1)); // ui
                transformed.varNames.push_back("v" + to_string(i + 1)); // vi

                for (size_t row = 0; row < A.size(); row++) {
                    if (transformed.A[row].size() < transformed.c.size()) {
                        transformed.A[row].resize(transformed.c.size(), 0);
                    }
                    double coeff = A[row][i];
                    // ui gets original coefficient
                    transformed.A[row][transformed.c.size() - 2] = coeff;
                    // vi gets negative of original coefficient
                    transformed.A[row][transformed.c.size() - 1] = -coeff;
                }
            }
        }

        return transformed;
    }
};

// Function to read problem from file
pair<LinearProgrammingProblem, bool> readProblemFromFile(const string &filename) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot open file '" << filename << "'" << endl;
        return {LinearProgrammingProblem("", LinearProgrammingProblem::MINIMIZATION), false};
    }

    string problemTypeStr;
    file >> problemTypeStr;

    LinearProgrammingProblem::ProblemType problemType;
    if (problemTypeStr == "MAXIMIZATION" || problemTypeStr == "max") {
        problemType = LinearProgrammingProblem::MAXIMIZATION;
    } else {
        problemType = LinearProgrammingProblem::MINIMIZATION;
    }

    // Read objective function coefficients
    vector<double> c;
    string line;

    // Read coefficients line
    getline(file, line); // Clear the newline
    getline(file, line);

    stringstream ss(line);
    double coeff;
    while (ss >> coeff) {
        c.push_back(coeff);
    }

    // Read constraints
    vector<vector<double> > A;
    vector<double> b;
    vector<string> signs;

    while (getline(file, line)) {
        if (line.empty()) continue;

        // Check if this is the sign conditions line
        if (line.find("true") == 0 || line.find("false") == 0) {
            break;
        }

        stringstream ss_line(line);
        vector<double> row;
        string token;

        // Read until we get a sign
        while (ss_line >> token) {
            // Check if token is a sign
            if (token == "=" || token == "<=" || token == ">=") {
                string sign = token;

                // Read right-hand side
                double rhs;
                if (ss_line >> rhs) {
                    b.push_back(rhs);
                    signs.push_back(sign);
                    A.push_back(row);
                }
                break;
            } else {
                // It's a coefficient
                row.push_back(stod(token));
            }
        }
    }

    // Read sign conditions
    vector<bool> nonNegative;
    stringstream ss_signs(line);
    string token;
    while (ss_signs >> token) {
        if (token == "true") {
            nonNegative.push_back(true);
        } else if (token == "false") {
            nonNegative.push_back(false);
        }
    }

    // Default all non-negative if not specified
    if (nonNegative.empty()) {
        nonNegative.resize(c.size(), true);
    }

    file.close();

    // Validate
    if (c.empty()) {
        cerr << "Error: No objective function coefficients found" << endl;
        return {LinearProgrammingProblem("", LinearProgrammingProblem::MINIMIZATION), false};
    }

    if (A.empty()) {
        cerr << "Error: No constraints found" << endl;
        return {LinearProgrammingProblem("", LinearProgrammingProblem::MINIMIZATION), false};
    }

    LinearProgrammingProblem problem("Original problem", problemType);
    problem.c = c;
    problem.A = A;
    problem.b = b;
    problem.signs = signs;
    problem.nonNegative = nonNegative;
    problem.setVariableNames(false);

    return {problem, true};
}

// Class for implementing TWO-PHASE simplex method
class SimplexSolver {
private:
    vector<vector<double> > table;
    vector<int> basis;
    int m, n; // m constraints, n total variables
    bool verbose;
    int origVars; // Original variables count
    vector<double> origC; // Original objective coefficients
    vector<string> varNames;
    int artStart; // Index where artificial variables start
    bool isMinimization;

    // Новые поля для отслеживания вырожденности
    int degenerateIterations; // Счетчик вырожденных итераций подряд
    vector<int> lastBasis; // Для отслеживания смены базиса

public:
    SimplexSolver(const LinearProgrammingProblem &problem, bool verbose = false)
        : verbose(verbose), origVars(problem.c.size()), degenerateIterations(0) {
        // Store original problem
        origC = problem.c;
        varNames = problem.varNames;
        m = problem.A.size();
        problem.type == LinearProgrammingProblem::MINIMIZATION ? isMinimization = true : isMinimization = false;

        // Count additional variables needed
        int slackCount = 0, surplusCount = 0, artificialCount = 0;

        for (const string &sign: problem.signs) {
            if (sign == "<=") slackCount++;
            else if (sign == ">=") {
                surplusCount++;
                artificialCount++;
            } else if (sign == "=") artificialCount++;
        }

        // Total variables: original + slack + surplus + artificial
        n = origVars + slackCount + surplusCount + artificialCount;
        artStart = origVars + slackCount + surplusCount;

        // Create simplex table: m constraints + 1 objective row for each phase
        table.resize(m + 2, vector<double>(n + 1, 0.0));
        basis.resize(m, -1);
        lastBasis = basis; // Инициализируем начальный базис

        if (verbose) {
            cout << "  Problem dimensions: " << m << " constraints, "
                    << origVars << " original variables\n";
            cout << "  Additional variables: " << slackCount << " slack, "
                    << surplusCount << " surplus, " << artificialCount << " artificial\n";
        }

        // Fill constraint matrix
        int slackIdx = 0, surplusIdx = 0, artIdx = 0;

        for (int i = 0; i < m; i++) {
            // Original variables
            for (int j = 0; j < origVars; j++) {
                table[i][j] = problem.A[i][j];
            }

            // RHS
            table[i][n] = problem.b[i];

            // Additional variables based on constraint type
            if (problem.signs[i] == "<=") {
                // Slack variable
                int slackPos = origVars + slackIdx;
                table[i][slackPos] = 1.0;
                basis[i] = slackPos;
                slackIdx++;
            } else if (problem.signs[i] == ">=") {
                // Surplus variable (negative)
                int surplusPos = origVars + slackCount + surplusIdx;
                table[i][surplusPos] = -1.0;

                // Artificial variable
                int artPos = artStart + artIdx;
                table[i][artPos] = 1.0;
                basis[i] = artPos;

                surplusIdx++;
                artIdx++;
            } else if (problem.signs[i] == "=") {
                // Artificial variable only
                int artPos = artStart + artIdx;
                table[i][artPos] = 1.0;
                basis[i] = artPos;
                artIdx++;
            }
        }

        // Initialize Phase I objective row: minimize W = sum of artificial variables
        // In simplex table for maximization, we work with -W
        for (int j = 0; j <= n; j++) {
            table[m][j] = 0.0;
        }

        // Set coefficients for artificial variables to -1 in -W row
        for (int i = 0; i < m; i++) {
            if (basis[i] >= artStart) {
                table[m][basis[i]] = -1.0;
            }
        }

        // Express artificial variables through non-basic variables
        // Subtract rows with artificial variables from Phase I objective row
        for (int i = 0; i < m; i++) {
            if (basis[i] >= artStart) {
                for (int j = 0; j <= n; j++) {
                    table[m][j] += table[i][j];
                }
            }
        }

        // Initialize Phase II objective row: original objective
        for (int j = 0; j <= n; j++) {
            table[m + 1][j] = 0.0;
        }

        // For minimization problem: we work with -F in simplex table
        double sign = (problem.type == LinearProgrammingProblem::MINIMIZATION) ? -1.0 : 1.0;
        for (int j = 0; j < origVars; j++) {
            table[m + 1][j] = sign * problem.c[j];
        }

        if (verbose) {
            printTable("Initial table for Phase I");
        }
    }

    // Новая функция для проверки вырожденности
    bool isDegenerateSolution() const {
        for (int i = 0; i < m; i++) {
            if (fabs(table[i][n]) < EPS) {
                return true;
            }
        }
        return false;
    }

    // Новая функция для проверки, изменился ли базис (кроме выходящей переменной)
    bool basisChanged(const vector<int>& oldBasis, int leavingRow, int enteringVar) const {
        for (int i = 0; i < m; i++) {
            if (i == leavingRow) {
                if (oldBasis[i] == enteringVar) return false; // Та же переменная
            } else {
                if (oldBasis[i] != basis[i]) return true; // Базис изменился
            }
        }
        return false;
    }

    // Новая функция для смены базиса без изменения точки
    bool changeBasisWithoutMoving(int objRow, bool isPhaseI) {
        if (verbose) {
            cout << "  Attempting to change basis without moving (degenerate case)\n";
        }

        // Ищем все вырожденные строки (с нулевой правой частью)
        vector<int> degenerateRows;
        for (int i = 0; i < m; i++) {
            if (fabs(table[i][n]) < EPS) {
                degenerateRows.push_back(i);
            }
        }

        if (degenerateRows.empty()) {
            if (verbose) cout << "  No degenerate rows found\n";
            return false;
        }

        // Для каждой вырожденной строки ищем кандидата на вход
        for (int row : degenerateRows) {
            int currentBasis = basis[row];

            // Ищем небазисную переменную с положительным коэффициентом в этой строке
            for (int j = 0; j < n; j++) {
                // Skip artificial variables in Phase II
                if (!isPhaseI && j >= artStart) continue;

                // Проверяем, что переменная не в базисе
                bool isBasic = false;
                for (int i = 0; i < m; i++) {
                    if (basis[i] == j) {
                        isBasic = true;
                        break;
                    }
                }
                if (isBasic) continue;

                // Проверяем условие uk[i] > 0 (положительный коэффициент в направлении)
                if (table[row][j] > EPS) {
                    // Также проверяем, что оценка не положительна (чтобы не ухудшить)
                    if (table[objRow][j] > EPS) {
                        continue; // Эта переменная улучшила бы целевую функцию
                    }

                    // Выполняем поворот с θ=0
                    if (verbose) {
                        cout << "  Changing basis without moving: "
                             << getVarName(j) << " enters, "
                             << getVarName(currentBasis) << " leaves (θ=0)\n";
                    }

                    pivot(row, j);
                    return true;
                }
            }
        }

        if (verbose) cout << "  No suitable pivot found for basis change without moving\n";
        return false;
    }

    pair<vector<double>, double> solve() {
        if (verbose) {
            cout << "\n=== PHASE I: Minimizing sum of artificial variables ===\n";
        }

        // Phase I: optimize artificial objective
        bool phase1Solved = simplexIterations(m, true);

        if (!phase1Solved) {
            if (verbose) cout << "  Phase I failed: problem may be unbounded\n";
            return {{}, numeric_limits<double>::infinity()};
        }

        // Check if optimal W = 0
        double W_value = -table[m][n]; // Convert -W to W
        if (verbose) {
            cout << "  Phase I optimal W = " << W_value << endl;
        }

        if (fabs(W_value) > EPS) {
            if (verbose) cout << "  No feasible solution found (artificial variables > 0)\n";
            return {{}, numeric_limits<double>::infinity()};
        }

        // Remove artificial variables from basis if possible
        bool artificialInBasis = false;
        for (int i = 0; i < m; i++) {
            if (basis[i] >= artStart) {
                artificialInBasis = true;
                // Try to pivot out artificial variable
                bool replaced = false;
                for (int j = 0; j < artStart; j++) {
                    if (fabs(table[i][j]) > 1e-10) {
                        pivot(i, j);
                        replaced = true;
                        if (verbose) {
                            cout << "  Replaced artificial variable in basis " << i + 1
                                    << " with variable " << getVarName(j) << endl;
                        }
                        break;
                    }
                }
                if (!replaced && verbose) {
                    cout << "  Warning: artificial variable cannot be pivoted out "
                            << "(redundant constraint)\n";
                }
            }
        }

        if (verbose) {
            cout << "\n=== PHASE II: Optimizing original objective ===\n";
        }

        // Phase II: optimize original objective
        // First, reconstruct Phase II objective row
        for (int j = 0; j <= n; j++) {
            table[m + 1][j] = 0.0;
        }

        // Set original coefficients with correct sign
        double sign = (origC[0] > 0 && origC[1] > 0) ? 1.0 : -1.0; // Determine sign based on problem
        for (int j = 0; j < origVars; j++) {
            table[m + 1][j] = -origC[j]; // Use negative for minimization in simplex table
        }

        // Express through basic variables
        for (int i = 0; i < m; i++) {
            if (basis[i] < origVars) {
                // Original variable in basis
                double coeff = table[m + 1][basis[i]];
                if (fabs(coeff) > 1e-10) {
                    for (int j = 0; j <= n; j++) {
                        table[m + 1][j] -= coeff * table[i][j];
                    }
                }
            }
        }

        // Set artificial variables coefficients to 0 in Phase II
        for (int j = artStart; j < n; j++) {
            table[m + 1][j] = 0.0;
        }

        if (verbose) {
            printTable("Initial table for Phase II");
        }

        bool phase2Solved = simplexIterations(m + 1, false);

        if (!phase2Solved) {
            if (verbose) cout << "  Phase II failed: problem may be unbounded\n";
            return {{}, numeric_limits<double>::infinity()};
        }

        // Extract solution
        vector<double> solution(origVars, 0.0);
        for (int i = 0; i < m; i++) {
            if (basis[i] < origVars) {
                solution[basis[i]] = table[i][n];
            }
        }

        double objective;
        if (isMinimization) {
            objective = table[m + 1][n]; // БЕЗ минуса для минимизации!
        } else {
            objective = -table[m + 1][n]; // С минусом для максимизации
        }

        if (verbose) {
            cout << "  Optimal solution found\n";
            cout << "  Objective value: F* = " << objective << endl;
        }

        return {solution, objective};
    }

private:
    string getVarName(int index) {
        if (index < origVars) return "x" + to_string(index + 1);
        else if (index < artStart) {
            return "v" + to_string(index - origVars + 1);
        } else return "y" + to_string(index - artStart + 1);
    }

    void printTable(const string &title) {
        if (!verbose) return;

        cout << "\n  " << title << ":\n";
        cout << setw(8) << "Basis" << " |";

        // Print column headers
        for (int j = 0; j < n; j++) {
            if (j < 10) {
                // Limit display to first 10 columns
                cout << setw(8) << getVarName(j);
            }
        }
        if (n >= 10) cout << " ...";
        cout << setw(8) << "b" << endl;

        // Print rows
        for (int i = 0; i < m; i++) {
            cout << setw(8) << getVarName(basis[i]) << " |";
            for (int j = 0; j < n; j++) {
                if (j < 10) {
                    cout << setw(8) << fixed << setprecision(3) << table[i][j];
                }
            }
            if (n >= 10) cout << " ...";
            cout << setw(8) << fixed << setprecision(3) << table[i][n] << endl;
        }

        // Print Phase I objective
        cout << setw(8) << "-W" << " |";
        for (int j = 0; j < n; j++) {
            if (j < 10) {
                cout << setw(8) << fixed << setprecision(3) << table[m][j];
            }
        }
        if (n >= 10) cout << " ...";
        cout << setw(8) << fixed << setprecision(3) << table[m][n] << endl;

        // Print Phase II objective
        cout << setw(8) << "-F" << " |";
        for (int j = 0; j < n; j++) {
            if (j < 10) {
                cout << setw(8) << fixed << setprecision(3) << table[m + 1][j];
            }
        }
        if (n >= 10) cout << " ...";
        cout << setw(8) << fixed << setprecision(3) << table[m + 1][n] << endl;
    }

    void pivot(int row, int col) {
        double pivotElem = table[row][col];

        if (fabs(pivotElem) < 1e-12) {
            throw runtime_error("Pivot element is zero");
        }

        // Normalize pivot row
        for (int j = 0; j <= n; j++) {
            table[row][j] /= pivotElem;
        }

        // Update other rows
        for (int i = 0; i <= m + 1; i++) {
            if (i != row) {
                double factor = table[i][col];
                if (fabs(factor) > 1e-12) {
                    for (int j = 0; j <= n; j++) {
                        table[i][j] -= factor * table[row][j];
                    }
                }
            }
        }

        // Update basis
        basis[row] = col;
    }

    bool simplexIterations(int objRow, bool isPhaseI) {
        int iterations = 0;
        degenerateIterations = 0;
        vector<int> previousBasis = basis;

        while (iterations < MAX_ITERATIONS) {
            iterations++;

            // Сохраняем текущий базис для сравнения
            vector<int> oldBasis = basis;

            // Find entering variable (most positive coefficient in objective row)
            int entering = -1;
            double maxCoeff = 0.0;

            for (int j = 0; j < n; j++) {
                // Skip artificial variables in Phase II
                if (!isPhaseI && j >= artStart) continue;

                // Skip basic variables
                bool isBasic = false;
                for (int i = 0; i < m; i++) {
                    if (basis[i] == j) {
                        isBasic = true;
                        break;
                    }
                }
                if (isBasic) continue;

                if (table[objRow][j] > maxCoeff + 1e-10) {
                    maxCoeff = table[objRow][j];
                    entering = j;
                }
            }

            // If no positive coefficients, optimal solution found
            if (entering == -1) {
                if (verbose) {
                    cout << "  Optimal reached at iteration " << iterations << endl;
                }
                return true;
            }

            // Find leaving variable (minimum ratio test)
            int leaving = -1;
            double minRatio = numeric_limits<double>::max();
            bool zeroRatioFound = false;
            vector<pair<double, int>> candidateRatios; // Для хранения всех кандидатов

            for (int i = 0; i < m; i++) {
                if (table[i][entering] > 1e-10) {
                    double ratio = table[i][n] / table[i][entering];

                    // Проверяем на вырожденность (θk = 0)
                    if (ratio < EPS) {
                        zeroRatioFound = true;
                    }

                    candidateRatios.push_back({ratio, i});

                    if (ratio < minRatio - 1e-10) {
                        minRatio = ratio;
                        leaving = i;
                    }
                    // Handle degeneracy: choose variable with smallest index
                    else if (fabs(ratio - minRatio) < 1e-10) {
                        if (leaving == -1 || basis[i] < basis[leaving]) {
                            minRatio = ratio;
                            leaving = i;
                        }
                    }
                }
            }

            // Явная проверка на вырожденность при вычислении θk
            bool isDegenerateStep = (minRatio < EPS);

            // Выводим информацию о вычислении θk
            if (verbose && isDegenerateStep) {
                cout << "  Degeneracy detected: Ok = " << minRatio
                     << " (close to zero)\n";

                // Показываем все кандидаты с нулевым отношением
                cout << "  Candidates with zero ratio: ";
                bool first = true;
                for (const auto& cand : candidateRatios) {
                    if (cand.first < EPS) {
                        if (!first) cout << ", ";
                        cout << getVarName(basis[cand.second]) << " (row " << cand.second + 1 << ")";
                        first = false;
                    }
                }
                if (first) cout << "none";
                cout << endl;
            }

            // Обработка случая, когда uk[i] > 0 для нулевой базисной переменной
            if (isDegenerateStep && zeroRatioFound) {
                // Проверяем, есть ли нулевые базисные переменные с uk[i] > 0
                bool zeroVarWithPositiveU = false;
                for (int i = 0; i < m; i++) {
                    if (fabs(table[i][n]) < EPS && table[i][entering] > EPS) {
                        zeroVarWithPositiveU = true;
                        if (verbose) {
                            cout << "  Zero basic variable " << getVarName(basis[i])
                                 << " has u[" << i << "] = " << table[i][entering] << " > 0\n";
                        }
                        break;
                    }
                }

                if (zeroVarWithPositiveU) {
                    // Пытаемся сменить базис без изменения точки
                    if (changeBasisWithoutMoving(objRow, isPhaseI)) {
                        degenerateIterations++;

                        if (verbose) {
                            cout << "  Basis changed without moving (degenerate iteration "
                                 << degenerateIterations << ")\n";
                        }

                        // Проверяем, не зациклились ли мы
                        if (degenerateIterations > m * 2) {
                            if (verbose) {
                                cout << "  Warning: Too many degenerate iterations, "
                                     << "possible cycling detected\n";
                            }
                        }

                        continue; // Продолжаем с новым базисом
                    }
                }
            }

            if (leaving == -1) {
                if (verbose) {
                    cout << "  Problem is unbounded!\n";
                    cout << "  Entering variable " << getVarName(entering)
                            << " can increase indefinitely\n";
                }
                return false;
            }

            // Проверка на вырожденность базисной переменной
            bool isLeavingDegenerate = (fabs(table[leaving][n]) < EPS);

            // Выводим подробную информацию о смене базиса
            if (verbose) {
                cout << "  Iteration " << iterations << ": "
                        << getVarName(entering) << " enters, "
                        << getVarName(basis[leaving]) << " leaves "
                        << "(pivot: " << table[leaving][entering]
                        << ", ratio: " << minRatio << ")";

                if (isLeavingDegenerate) {
                    cout << " [DEGENERATE: " << getVarName(basis[leaving])
                         << " = " << table[leaving][n] << "]";
                }
                cout << "\n";

                // Дополнительная информация о типе шага
                if (isDegenerateStep) {
                    cout << "  Degenerate step: O = " << minRatio
                         << " (point doesn't change)\n";
                } else {
                    cout << "  Regular step: O = " << minRatio
                         << " (moving to new point)\n";
                }

                // Информация о новом базисе
                cout << "  New basis variables: ";
                for (int i = 0; i < m; i++) {
                    if (i > 0) cout << ", ";
                    cout << getVarName(basis[i])
                         << " = " << fixed << setprecision(4) << table[i][n];
                }
                cout << endl;
            }

            // Check for degeneracy (старая проверка, оставляем для совместимости)
            if (fabs(table[leaving][n]) < EPS) {
                degenerateIterations++;
                if (verbose) {
                    cout << "  ⚠ Degenerate pivot at iteration " << iterations
                            << ": basic variable " << getVarName(basis[leaving])
                            << " = " << table[leaving][n]
                            << ", degenerate iterations count: " << degenerateIterations << endl;
                }
            } else {
                degenerateIterations = 0; // Сбрасываем счетчик при невырожденном шаге
            }

            // Perform pivot
            pivot(leaving, entering);

            // Проверяем, действительно ли изменился базис
            bool basisActuallyChanged = basisChanged(oldBasis, leaving, entering);
            if (verbose && !basisActuallyChanged && isDegenerateStep) {
                cout << "  Note: Basis composition unchanged (only permutation)\n";
            }

            if (verbose && iterations <= 5) {
                printTable("After iteration " + to_string(iterations));
            }

            // Сохраняем текущий базис
            previousBasis = basis;
        }

        if (verbose) cout << "  Maximum iterations exceeded\n";
        return false;
    }
};

// Class for solving by extreme points enumeration (for canonical form)
class ExtremePointsSolver {
private:
    LinearProgrammingProblem problem; // Problem in CANONICAL form
    bool verbose;

public:
    ExtremePointsSolver(const LinearProgrammingProblem &problem, bool verbose = false)
        : problem(problem), verbose(verbose) {
        // Ensure we're working with canonical form
        if (verbose) {
            // Check if all signs are "="
            bool allEqual = true;
            for (const auto &sign: problem.signs) {
                if (sign != "=") allEqual = false;
            }
            if (!allEqual) {
                cout << "  Warning: Problem not in canonical form (not all constraints are '=')\n";
            }
        }
    }

    pair<vector<double>, double> solve() {
        if (verbose) {
            cout << "\nStarting extreme points enumeration...\n";
            cout << "  Problem dimensions: " << problem.A.size() << " constraints, "
                    << problem.c.size() << " variables\n";
            cout << "  SLE solving method: Gauss method with pivot selection\n";
        }

        int m = problem.A.size(); // Number of constraints/equations
        int n = problem.c.size(); // Number of variables

        if (m > n) {
            if (verbose) {
                cout << "  Cannot solve: more constraints (" << m
                        << ") than variables (" << n << ")\n";
            }
            return {
                {}, (problem.type == LinearProgrammingProblem::MINIMIZATION)
                        ? numeric_limits<double>::infinity()
                        : -numeric_limits<double>::infinity()
            };
        }

        // Validate that all variables are non-negative in canonical form
        for (int i = 0; i < n; i++) {
            if (!problem.nonNegative[i] && verbose) {
                cout << "  Warning: Variable x" << i + 1 << " is not non-negative\n";
            }
        }

        vector<double> bestSolution;
        double bestValue = (problem.type == LinearProgrammingProblem::MAXIMIZATION)
                               ? -numeric_limits<double>::infinity()
                               : numeric_limits<double>::infinity();
        int validPoints = 0;
        int totalCombinations = 0;

        // Generate all combinations of m variables from n (basis variables)
        // We'll use combinatorial numbers C(n, m)
        vector<bool> mask(n, false);
        if (m > 0) {
            fill(mask.begin(), mask.begin() + m, true);
        }

        do {
            totalCombinations++;
            vector<int> combo;
            for (int i = 0; i < n; i++) {
                if (mask[i]) combo.push_back(i);
            }

            if (combo.size() != (size_t) m) continue;

            if (verbose && totalCombinations <= 10) {
                cout << "  Checking combination " << totalCombinations
                        << ": basis {";
                for (size_t i = 0; i < combo.size(); i++) {
                    cout << "x" << combo[i] + 1;
                    if (i < combo.size() - 1) cout << ", ";
                }
                cout << "}\n";
            }

            // Create submatrix for basis variables
            vector<vector<double> > A_basis(m, vector<double>(m));
            vector<double> b_basis = problem.b; // Copy RHS

            for (int i = 0; i < m; i++) {
                for (int j = 0; j < m; j++) {
                    A_basis[i][j] = problem.A[i][combo[j]];
                }
            }

            // Solve system A_basis * x_basis = b
            vector<double> x_basis;
            try {
                x_basis = LinearSystemSolver::solveGauss(A_basis, b_basis);
            } catch (const runtime_error &e) {
                if (verbose && totalCombinations <= 10) {
                    cout << "    System is singular, skipping\n";
                }
                continue; // System is singular - skip this combination
            }

            // Build full solution vector (non-basic variables = 0)
            vector<double> x(n, 0);
            for (int i = 0; i < m; i++) {
                x[combo[i]] = x_basis[i];
            }

            // Check feasibility: all variables must be non-negative
            bool feasible = true;
            for (int i = 0; i < n; i++) {
                if (x[i] < -EPS) {
                    // Slight negative tolerance
                    feasible = false;
                    if (verbose && totalCombinations <= 10) {
                        cout << "    Variable x" << i + 1 << " = " << x[i]
                                << " < 0, infeasible\n";
                    }
                    break;
                }
            }

            if (!feasible) continue;

            // Also check that solution satisfies all constraints (should be automatic)
            for (int i = 0; i < m; i++) {
                double leftSide = 0;
                for (int j = 0; j < n; j++) {
                    leftSide += problem.A[i][j] * x[j];
                }
                if (fabs(leftSide - problem.b[i]) > EPS) {
                    feasible = false;
                    if (verbose) {
                        cout << "    Constraint " << i + 1 << " violated: "
                                << leftSide << " != " << problem.b[i] << "\n";
                    }
                    break;
                }
            }

            if (!feasible) continue;

            validPoints++;

            // Calculate objective value
            double value = 0;
            for (int i = 0; i < n; i++) {
                value += problem.c[i] * x[i];
            }

            if (verbose) {
                cout << "  Extreme point #" << validPoints << ": F = "
                        << fixed << setprecision(4) << value << "\n";
                cout << "    Variables: ";
                for (int i = 0; i < n; i++) {
                    if (i > 0) cout << ", ";
                    cout << "x" << i + 1 << "=" << x[i];
                }
                cout << "\n";
            }

            // Update best solution
            if ((problem.type == LinearProgrammingProblem::MAXIMIZATION && value > bestValue) ||
                (problem.type == LinearProgrammingProblem::MINIMIZATION && value < bestValue)) {
                bestValue = value;
                bestSolution = x;
            }
        } while (prev_permutation(mask.begin(), mask.end()));

        if (verbose) {
            cout << "  Total combinations checked: " << totalCombinations << "\n";
            cout << "  Total feasible extreme points found: " << validPoints << "\n";
        }

        if (validPoints == 0) {
            if (verbose) cout << "  No feasible extreme points found\n";
            return {
                {}, (problem.type == LinearProgrammingProblem::MINIMIZATION)
                        ? numeric_limits<double>::infinity()
                        : -numeric_limits<double>::infinity()
            };
        }

        return {bestSolution, bestValue};
    }
};

// Main function
int main() {
    cout << "==================================================\n";
    cout << "        LINEAR PROGRAMMING PROBLEM SOLVER\n";
    cout << "               SIMPLEX METHOD\n";
    cout << "==================================================\n\n";

    // Ask for filename
    string filename;
    cout << "Enter the problem file name (e.g., '../test.txt'): ";
    cin >> filename;

    // Read problem from file
    cout << "\nReading problem from file: " << filename << "\n\n";

    auto [problem, success] = readProblemFromFile(filename);
    if (!success) {
        cout << "Failed to read problem from file. Exiting...\n";
        return 1;
    }

    // ====== 1. DIRECT PROBLEM ======
    cout << "------1. DIRECT PROBLEM (x variables)\n";

    const int restrictions_quantity = problem.b.size();
    int equations_quantity = 0;
    int inequality_quantity = 0;
    int nonnegative_quantity = 0;

    for (int i = 0; i < restrictions_quantity; i++) {
        if (problem.signs[i] == "=") equations_quantity++;
        else inequality_quantity++;

        if (problem.nonNegative[i] == true) nonnegative_quantity++;
    }


    std::pair<std::string, int> type;
    equations_quantity == restrictions_quantity
        ? type = {"CANONICAL", 1}
        : (inequality_quantity == restrictions_quantity ? type = {"SYMMETRIC", 2} : type = {"GENERAL", 0});

    if (nonnegative_quantity != restrictions_quantity) type = {"GENERAL", 0};

    cout << "This is " << type.first << " form of LP problem:\n";
    problem.printCompact(type.second);
    cout << endl;

    LinearProgrammingProblem canonical{};
    if (type.first != "CANONICAL") {
        cout << "Convert to CANONICAL form:\n";
        canonical = problem.toCanonical();
        canonical.printCompact(LinearProgrammingProblem::CANONICAL);
        cout << endl;
    } else canonical = problem;

    LinearProgrammingProblem symmetric{};
    if (type.first != "SYMMETRIC") {
        cout << "Convert to SYMMETRIC form (all >=):\n";
        symmetric = problem.toSymmetric();
        symmetric.printCompact(LinearProgrammingProblem::SYMMETRIC);
        cout << endl;
    } else symmetric = problem;


    // ====== 2. DUAL PROBLEM ======
    cout << "------2. DUAL PROBLEM (y variables)\n";

    cout << "Dual to GENERAL form:\n";
    LinearProgrammingProblem dualGeneral = problem.getDual();
    dualGeneral.printCompact(LinearProgrammingProblem::GENERAL);
    cout << endl;

    cout << "Dual to CANONICAL form:\n";
    LinearProgrammingProblem dualCanonical = canonical.getDual();
    dualCanonical.printCompact(LinearProgrammingProblem::GENERAL);
    cout << endl;

    cout << "Dual to SYMMETRIC form:\n";
    LinearProgrammingProblem dualSymmetric = symmetric.getDual();
    dualSymmetric.printCompact(LinearProgrammingProblem::GENERAL);
    cout << endl;

    // ====== 3. SIMPLEX METHOD ======
    cout << "\n------3. SIMPLEX METHOD (Two-Phase)\n";

    cout << "1) Simplex method for DIRECT problem:\n";
    SimplexSolver simplexSolver(canonical, true);
    auto [simplexSolution, simplexValue] = simplexSolver.solve();

    if (simplexValue != numeric_limits<double>::infinity()) {
        cout << "  Optimal solution found\n";
        cout << "  Optimal value: F* = " << simplexValue << endl;
        cout << "  Variables: ";
        for (size_t i = 0; i < simplexSolution.size(); i++) {
            cout << "x" << i + 1 << " = " << fixed << setprecision(4) << simplexSolution[i];
            if (i < simplexSolution.size() - 1) cout << ", ";
        }
        cout << endl;
    } else {
        cout << "  Problem is infeasible or unbounded\n";
    }
    cout << endl;

    cout << "2) Simplex method for DUAL problem:\n";
    LinearProgrammingProblem canonical_dualGeneral = dualGeneral.toCanonical();
    SimplexSolver dualSimplexSolver(canonical_dualGeneral, true);
    auto [dualSolution, dualValue] = dualSimplexSolver.solve();

    if (dualValue != numeric_limits<double>::infinity()) {
        cout << "  Optimal solution found\n";
        cout << "  Optimal value: G* = " << dualValue << endl;
        cout << "  Variables: ";
        for (size_t i = 0; i < dualSolution.size(); i++) {
            cout << "y" << i + 1 << " = " << fixed << setprecision(4) << dualSolution[i];
            if (i < dualSolution.size() - 1) cout << ", ";
        }
        cout << endl;
    } else {
        cout << "  Dual problem is infeasible or unbounded\n";
    }
    cout << endl;

    // ====== 4. EXTREME POINTS METHOD ======
    cout << "------4. EXTREME POINTS ENUMERATION METHOD\n";
    cout << "  (SLE solving method: Gauss method with pivot selection)\n\n";

    ExtremePointsSolver extremeSolver(canonical, true);
    auto [extremeSolution, extremeValue] = extremeSolver.solve();

    if (extremeValue != numeric_limits<double>::infinity() &&
        extremeValue != -numeric_limits<double>::infinity()) {
        cout << "  Optimal solution found\n";
        cout << "  Optimal value: F* = " << extremeValue << endl;
        cout << "  Variables: ";
        for (size_t i = 0; i < extremeSolution.size(); i++) {
            cout << "x" << i + 1 << " = " << fixed << setprecision(4) << extremeSolution[i];
            if (i < extremeSolution.size() - 1) cout << ", ";
        }
        cout << endl;
    } else {
        cout << "  No feasible extreme points found\n";
    }
    cout << endl;

    // ====== 5. RESULTS COMPARISON ======
    cout << "------5. RESULTS COMPARISON\n";

    dualValue*=-1;

    bool hasSimplex = (simplexValue != numeric_limits<double>::infinity());
    bool hasExtreme = (extremeValue != numeric_limits<double>::infinity() &&
                       extremeValue != -numeric_limits<double>::infinity());
    bool hasDual = (dualValue != numeric_limits<double>::infinity());

    if (hasSimplex && hasExtreme && hasDual) {
        cout << "  Simplex method:      F* = " << simplexValue << endl;
        cout << "  Extreme points:      F* = " << extremeValue << endl;
        cout << "  Duality theorem:     F* = " << simplexValue << ", G* = " << dualValue << endl;

        if (abs(simplexValue - extremeValue) < EPS) {
            cout << "  Results from both methods match!\n";
        } else {
            cout << "  Results differ! Difference: " << abs(simplexValue - extremeValue) << endl;
        }

        if (abs(simplexValue - dualValue) < EPS) {
            cout << "  Duality theorem holds (F* = G*)\n";
        } else {
            cout << "  Duality theorem discrepancy: " << abs(simplexValue - dualValue) << endl;
        }
    } else {
        cout << "  Warning: Not all methods found solutions\n";
        if (!hasSimplex) cout << "    - Simplex method failed\n";
        if (!hasExtreme) cout << "    - Extreme points method failed\n";
        if (!hasDual) cout << "    - Dual problem solution failed\n";
    }
    cout << endl;

    // ====== 6. PARAMETERS AND INTERMEDIATE RESULTS ======
    cout << "------6. PARAMETERS AND INTERMEDIATE RESULTS\n";

    char choice;
    cout << "Do you want to display detailed parameters and intermediate results? (y/n): ";
    cin >> choice;

    if (choice == 'y' || choice == 'Y') {
        cout << "\nDETAILED PARAMETERS:\n";
        cout << "====================\n";

        cout << "\nProblem dimensions:\n";
        cout << "  Variables: " << problem.c.size() << endl;
        cout << "  Constraints: " << problem.A.size() << endl;

        cout << "\nObjective function coefficients:\n  ";
        for (size_t i = 0; i < problem.c.size(); i++) {
            cout << "c" << i + 1 << " = " << problem.c[i];
            if (i < problem.c.size() - 1) cout << ", ";
        }

        cout << "\n\nConstraint matrix A (" << problem.A.size() << "x"
                << (problem.A.empty() ? 0 : problem.A[0].size()) << "):\n";
        for (size_t i = 0; i < problem.A.size(); i++) {
            cout << "  ";
            for (size_t j = 0; j < problem.A[i].size(); j++) {
                cout << setw(6) << problem.A[i][j];
            }
            cout << "   " << problem.signs[i] << " " << problem.b[i] << endl;
        }

        cout << "\nRight-hand sides b:\n  ";
        for (size_t i = 0; i < problem.b.size(); i++) {
            cout << "b" << i + 1 << " = " << problem.b[i];
            if (i < problem.b.size() - 1) cout << ", ";
        }

        cout << "\n\nConstraint signs:\n  ";
        for (size_t i = 0; i < problem.signs.size(); i++) {
            cout << problem.signs[i];
            if (i < problem.signs.size() - 1) cout << ", ";
        }

        cout << "\n\nSign restrictions:\n  ";
        int nonNegCount = 0;
        for (size_t i = 0; i < problem.nonNegative.size(); i++) {
            if (problem.nonNegative[i]) nonNegCount++;
        }
        cout << nonNegCount << " non-negative variables";
        if (nonNegCount > 0) {
            cout << " (";
            bool first = true;
            for (size_t i = 0; i < problem.nonNegative.size(); i++) {
                if (problem.nonNegative[i]) {
                    if (!first) cout << ", ";
                    cout << "x" << i + 1;
                    first = false;
                }
            }
            cout << " >= 0)";
        }
        int freeCount = problem.nonNegative.size() - nonNegCount;
        cout << "\n  " << freeCount << " free variable";
        if (freeCount != 1) cout << "s";
        if (freeCount > 0) {
            cout << " (";
            bool first = true;
            for (size_t i = 0; i < problem.nonNegative.size(); i++) {
                if (!problem.nonNegative[i]) {
                    if (!first) cout << ", ";
                    cout << "x" << i + 1;
                    first = false;
                }
            }
            cout << ")";
        }
        cout << endl;

        cout << "\nCanonical form has " << canonical.c.size() - problem.c.size()
                << " additional variables (slack/surplus)\n";
    }

    cout << "\n==================================================\n";
    cout << "                 SOLUTION COMPLETED\n";
    cout << "==================================================\n";

    return 0;
}

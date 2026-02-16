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
//constexpr int MAX_ITERATIONS = 1000;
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
    int max_iterations;

    // Для отслеживания вырожденности
    int degenerateIterations;
    vector<int> lastBasis;

public:
    SimplexSolver(const LinearProgrammingProblem &problem, bool verbose = false)
        : verbose(verbose), origVars(problem.c.size()), degenerateIterations(0) {

        origC = problem.c;
        varNames = problem.varNames;
        m = problem.A.size();
        isMinimization = (problem.type == LinearProgrammingProblem::MINIMIZATION);

        // Подсчет дополнительных переменных
        int slackCount = 0, surplusCount = 0, artificialCount = 0;
        for (const string &sign: problem.signs) {
            if (sign == "<=") slackCount++;
            else if (sign == ">=") { surplusCount++; artificialCount++; }
            else if (sign == "=") artificialCount++;
        }

        n = origVars + slackCount + surplusCount + artificialCount;
        artStart = origVars + slackCount + surplusCount;

        // Создание симплекс-таблицы
        table.resize(m + 2, vector<double>(n + 1, 0.0));
        basis.resize(m, -1);
        lastBasis = basis;

        if (verbose) {
            cout << "  Problem dimensions: " << m << " constraints, "
                 << origVars << " original variables\n";
            cout << "  Additional variables: " << slackCount << " slack, "
                 << surplusCount << " surplus, " << artificialCount << " artificial\n";
        }

        // Заполнение матрицы ограничений
        int slackIdx = 0, surplusIdx = 0, artIdx = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < origVars; j++) table[i][j] = problem.A[i][j];
            table[i][n] = problem.b[i]; // RHS

            if (problem.signs[i] == "<=") {
                int slackPos = origVars + slackIdx;
                table[i][slackPos] = 1.0;
                basis[i] = slackPos;
                slackIdx++;
            }
            else if (problem.signs[i] == ">=") {
                int surplusPos = origVars + slackCount + surplusIdx;
                table[i][surplusPos] = -1.0;
                int artPos = artStart + artIdx;
                table[i][artPos] = 1.0;
                basis[i] = artPos;
                surplusIdx++; artIdx++;
            }
            else if (problem.signs[i] == "=") {
                int artPos = artStart + artIdx;
                table[i][artPos] = 1.0;
                basis[i] = artPos;
                artIdx++;
            }
        }

        // ------------------------------------------------------------
        // КЛЮЧЕВОЕ ИЗМЕНЕНИЕ 1: ГАРАНТИЯ b ≥ 0 (умножаем строки с b<0 на -1)
        // ------------------------------------------------------------
        ensureNonNegativeRHS();

        // Инициализация Phase I: минимизация W = сумма искусственных
        for (int j = 0; j <= n; j++) table[m][j] = 0.0;
        for (int i = 0; i < m; i++) {
            if (basis[i] >= artStart) table[m][basis[i]] = -1.0;
        }
        for (int i = 0; i < m; i++) {
            if (basis[i] >= artStart) {
                for (int j = 0; j <= n; j++) table[m][j] += table[i][j];
            }
        }

        // Инициализация Phase II
        for (int j = 0; j <= n; j++) table[m + 1][j] = 0.0;
        double sign = isMinimization ? -1.0 : 1.0;
        for (int j = 0; j < origVars; j++) table[m + 1][j] = sign * problem.c[j];

        max_iterations = tgamma(n+1) / (tgamma(m+1) * tgamma(n-m+1)) * 2;

        if (verbose) printTable("Initial table for Phase I");
    }

private:
    // гарантируем b ≥ 0
    void ensureNonNegativeRHS() {
        for (int i = 0; i < m; i++) {
            if (table[i][n] < -EPS) {
                for (int j = 0; j <= n; j++) {
                    table[i][j] *= -1;
                }
                if (verbose) {
                    cout << "  Row " << i+1 << " multiplied by -1 (b = "
                         << -table[i][n] << " → " << table[i][n] << ")\n";
                }
            }
        }
    }

public:
    pair<vector<double>, double> solve() {
        if (verbose) cout << "\n=== PHASE I: Minimizing sum of artificial variables ===\n";

        // Фаза I
        bool phase1Solved = simplexIterations(m, true);
        if (!phase1Solved) return {{}, numeric_limits<double>::infinity()};

        double W_value = -table[m][n];
        if (verbose) cout << "  Phase I optimal W = " << W_value << endl;

        // W > 0 -> несовместна
        if (fabs(W_value) > EPS) {
            if (verbose) cout << "  W > 0 -> S is empty, there is no solution\n";
            return {{}, numeric_limits<double>::infinity()};
        }

        // W = 0 -> допустимое решение
        if (verbose) cout << "  W = 0 -> found x* - support vector\n";

        // проверка на вырожденность
        bool hasArtificialInBasis = false;
        bool degenerateCase = false;

        for (int i = 0; i < m; i++) {
            if (basis[i] >= artStart) {
                hasArtificialInBasis = true;
                // Искусственная переменная в базисе с НУЛЕВЫМ значением = вырожденность
                if (fabs(table[i][n]) < EPS) {
                    degenerateCase = true;
                    if (verbose) {
                        cout << "  Degenerate case: artificial variable "
                             << getVarName(basis[i]) << " = 0 in basis\n";
                    }
                }
            }
        }

        // замена базиса при вырожденности опорного вектора
        if (degenerateCase) {
            if (verbose) cout << "\n  --- Degenerate case: replacing artificial variables ---\n";

            for (int i = 0; i < m; i++) {
                if (basis[i] >= artStart && fabs(table[i][n]) < EPS) {
                    replaceArtificialVariable(i);
                }
            }

            if (verbose) {
                cout << "  --- Replacement complete ---\n";
                printTable("Basis after artificial replacement");
            }
        }
        else if (hasArtificialInBasis) {
            if (verbose) {
                cout << "  Non-degenerate case: artificial variables are non-basic\n";
                cout << "  Proceeding directly to Phase II\n";
            }
        }

        // ------------------------------------------------------------
        // ФАЗА II
        // ------------------------------------------------------------
        if (verbose) cout << "\n=== PHASE II: Optimizing original objective ===\n";

        // Восстанавливаем исходную целевую функцию
        for (int j = 0; j <= n; j++) table[m + 1][j] = 0.0;
        for (int j = 0; j < origVars; j++) table[m + 1][j] = -origC[j];

        // Выражаем через базисные переменные
        for (int i = 0; i < m; i++) {
            if (basis[i] < origVars) {
                double coeff = table[m + 1][basis[i]];
                if (fabs(coeff) > EPS) {
                    for (int j = 0; j <= n; j++) {
                        table[m + 1][j] -= coeff * table[i][j];
                    }
                }
            }
        }

        // Обнуляем искусственные переменные в целевой функции
        for (int j = artStart; j < n; j++) table[m + 1][j] = 0.0;

        if (verbose) printTable("Initial table for Phase II");

        bool phase2Solved = simplexIterations(m + 1, false);
        if (!phase2Solved) return {{}, numeric_limits<double>::infinity()};

        // Извлечение решения
        vector<double> solution(origVars, 0.0);
        for (int i = 0; i < m; i++) {
            if (basis[i] < origVars) solution[basis[i]] = table[i][n];
        }

        double objective = isMinimization ? table[m + 1][n] : -table[m + 1][n];

        if (verbose) cout << "  Optimal solution found, F* = " << objective << endl;

        return {solution, objective};
    }

private:
    // ЗАМЕНА ИСКУССТВЕННОЙ ПЕРЕМЕННОЙ (θ = 0)
    bool replaceArtificialVariable(int row) {
        int artificialVar = basis[row];

        if (verbose) {
            cout << "    Replacing artificial variable " << getVarName(artificialVar)
                 << " in row " << row + 1 << " (value = " << table[row][n] << ")\n";
        }

        // Ищем столбец с ненулевым коэффициентом в этой строке
        for (int j = 0; j < artStart; j++) {
            // Проверяем, что переменная не в базисе
            bool isBasic = false;
            for (int i = 0; i < m; i++) {
                if (basis[i] == j) { isBasic = true; break; }
            }
            if (isBasic) continue;

            // Проверяем ненулевой коэффициент
            if (fabs(table[row][j]) > EPS) {
                if (verbose) {
                    cout << "      Found candidate: " << getVarName(j)
                         << " with coefficient " << table[row][j] << "\n";
                }

                // Выполняем поворот с θ = 0
                pivot(row, j);

                if (verbose) {
                    cout << "      Replaced with " << getVarName(j) << "\n";
                }
                return true;
            }
        }

        if (verbose) {
            cout << "      No suitable replacement found (redundant constraint)\n";
        }
        return false;
    }

    string getVarName(int index) {
        if (index < origVars) return "x" + to_string(index + 1);
        else if (index < artStart) return "s" + to_string(index - origVars + 1);
        else return "y" + to_string(index - artStart + 1);
    }

    void pivot(int row, int col) {
        double pivotElem = table[row][col];
        if (fabs(pivotElem) < 1e-12) throw runtime_error("Pivot element is zero");

        // Нормируем ведущую строку
        for (int j = 0; j <= n; j++) table[row][j] /= pivotElem;

        // Обновляем остальные строки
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

        basis[row] = col;
    }

    bool simplexIterations(int objRow, bool isPhaseI) {
        int iterations = 0;
        degenerateIterations = 0;

        while (iterations < max_iterations) {
            iterations++;

            // Поиск вводимой переменной (макс положительная оценка)
            int entering = -1;
            double maxCoeff = 0.0;

            for (int j = 0; j < n; j++) {
                if (!isPhaseI && j >= artStart) continue;

                bool isBasic = false;
                for (int i = 0; i < m; i++) {
                    if (basis[i] == j) { isBasic = true; break; }
                }
                if (isBasic) continue;

                if (table[objRow][j] > maxCoeff + 1e-10) {
                    maxCoeff = table[objRow][j];
                    entering = j;
                }
            }

            if (entering == -1) {
                if (verbose) cout << "  Optimal reached at iteration " << iterations << endl;
                return true;
            }

            // Поиск выводимой переменной (минимум отношения)
            int leaving = -1;
            double minRatio = numeric_limits<double>::max();

            for (int i = 0; i < m; i++) {
                if (table[i][entering] > EPS) {
                    double ratio = table[i][n] / table[i][entering];
                    if (ratio < minRatio - EPS) {
                        minRatio = ratio;
                        leaving = i;
                    }
                    else if (fabs(ratio - minRatio) < EPS) {
                        if (leaving == -1 || basis[i] < basis[leaving]) {
                            minRatio = ratio;
                            leaving = i;
                        }
                    }
                }
            }

            if (leaving == -1) {
                if (verbose) cout << "  Problem is unbounded!\n";
                return false;
            }

            if (verbose) {
                cout << "  Iteration " << iterations << ": "
                     << getVarName(entering) << " enters, "
                     << getVarName(basis[leaving]) << " leaves "
                     << "(step = " << minRatio << ")\n";
            }

            pivot(leaving, entering);
        }

        if (verbose) cout << "  Maximum iterations exceeded\n";
        return false;
    }

    void printTable(const string &title) {
        if (!verbose) return;

        cout << "\n  " << title << ":\n";
        cout << setw(8) << "Basis" << " |";

        // Заголовки столбцов
        vector<int> displayedIndices;
        for (int j = 0; j < n && j < 8; j++) {
            cout << setw(8) << getVarName(j);
            displayedIndices.push_back(j);
        }
        if (n > 8) cout << "   ...";
        cout << setw(8) << "b" << endl;

        // Строки ограничений
        for (int i = 0; i < m; i++) {
            cout << setw(8) << getVarName(basis[i]) << " |";
            for (int j : displayedIndices) {
                cout << setw(8) << fixed << setprecision(2) << table[i][j];
            }
            if (n > 8) cout << "   ...";
            cout << setw(8) << fixed << setprecision(2) << table[i][n] << endl;
        }

        // Строка Phase I
        cout << setw(8) << "-W" << " |";
        for (int j : displayedIndices) {
            cout << setw(8) << fixed << setprecision(2) << table[m][j];
        }
        if (n > 8) cout << "   ...";
        cout << setw(8) << fixed << setprecision(2) << table[m][n] << endl;

        // Строка Phase II
        cout << setw(8) << "-F" << " |";
        for (int j : displayedIndices) {
            cout << setw(8) << fixed << setprecision(2) << table[m + 1][j];
        }
        if (n > 8) cout << "   ...";
        cout << setw(8) << fixed << setprecision(2) << table[m + 1][n] << endl;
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
                        << fixed << setprecision(2) << value << "\n";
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
    cout << "\n------3. SIMPLEX METHOD (Two-Phase) - RESULTS ONLY\n";

    cout << "1) Simplex method for DIRECT problem:\n";
    SimplexSolver simplexSolver(canonical, false);  // verbose = false
    auto [simplexSolution, simplexValue] = simplexSolver.solve();

    if (simplexValue != numeric_limits<double>::infinity()) {
        cout << "  Optimal solution found\n";
        cout << "  Optimal value: F* = " <<fixed << setprecision(2) << simplexValue << endl;
        cout << "  Variables: ";
        for (size_t i = 0; i < simplexSolution.size(); i++) {
            cout << "x" << i + 1 << " = " << fixed << setprecision(2) << simplexSolution[i];
            if (i < simplexSolution.size() - 1) cout << ", ";
        }
        cout << endl;
    } else {
        cout << "  Problem is infeasible or unbounded\n";
    }
    cout << endl;

    cout << "2) Simplex method for DUAL problem:\n";
    LinearProgrammingProblem canonical_dualGeneral = dualGeneral.toCanonical();
    SimplexSolver dualSimplexSolver(canonical_dualGeneral, false);  // verbose = false
    auto [dualSolution, dualValue] = dualSimplexSolver.solve();
    dualValue*=-1;

    if (dualValue != numeric_limits<double>::infinity()) {
        cout << "  Optimal solution found\n";
        cout << "  Optimal value: G* = " << dualValue << endl;
        cout << "  Variables: ";
        for (size_t i = 0; i < dualSolution.size(); i++) {
            cout << "y" << i + 1 << " = " << fixed << setprecision(2) << dualSolution[i];
            if (i < dualSolution.size() - 1) cout << ", ";
        }
        cout << endl;
    } else {
        cout << "  Dual problem is infeasible or unbounded\n";
    }
    cout << endl;

    // ====== 4. EXTREME POINTS METHOD ======
    cout << "------4. EXTREME POINTS ENUMERATION METHOD - RESULTS ONLY\n";
    cout << "  (SLE solving method: Gauss method with pivot selection)\n\n";

    ExtremePointsSolver extremeSolver(canonical, false);  // verbose = false
    auto [extremeSolution, extremeValue] = extremeSolver.solve();

    if (extremeValue != numeric_limits<double>::infinity() &&
        extremeValue != -numeric_limits<double>::infinity()) {
        cout << "  Optimal solution found\n";
        cout << "  Optimal value: F* = " << extremeValue << endl;
        cout << "  Variables: ";
        for (size_t i = 0; i < extremeSolution.size(); i++) {
            cout << "x" << i + 1 << " = " << fixed << setprecision(2) << extremeSolution[i];
            if (i < extremeSolution.size() - 1) cout << ", ";
        }
        cout << endl;
    } else {
        cout << "  No feasible extreme points found\n";
    }
    cout << endl;

    // ====== 5. RESULTS COMPARISON ======
    cout << "------5. RESULTS COMPARISON\n";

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

    // ====== 6. DETAILED ITERATIONS ======
    cout << "------6. DETAILED ITERATIONS AND INTERMEDIATE RESULTS\n";

    char choice;
    cout << "Do you want to display detailed iterations and intermediate results? (y/n): ";
    cin >> choice;

    if (choice == 'y' || choice == 'Y') {
        bool continueDetailedView = true;

        while (continueDetailedView) {
            cout << "\n------ DETAILED VIEW MENU ------\n";
            cout << "Select which method to examine in detail:\n";
            cout << "  1. Simplex method for DIRECT problem\n";
            cout << "  2. Simplex method for DUAL problem\n";
            cout << "  3. Extreme points enumeration method\n";
            cout << "  4. Problem parameters and statistics\n";
            cout << "  5. Exit detailed view\n";
            cout << "Your choice (1-5): ";

            int detailedChoice;
            cin >> detailedChoice;

            switch (detailedChoice) {
                case 1: {
                    cout << "\n\n------ DETAILED SIMPLEX ITERATIONS FOR DIRECT PROBLEM ------\n";
                    SimplexSolver simplexSolverVerbose(canonical, true);
                    auto [simplexSolutionVerbose, simplexValueVerbose] = simplexSolverVerbose.solve();

                    cout << "\n------ END OF DETAILED SIMPLEX (DIRECT) ------\n";
                    break;
                }
                case 2: {
                    cout << "\n\n------ DETAILED SIMPLEX ITERATIONS FOR DUAL PROBLEM ------\n";
                    SimplexSolver dualSimplexSolverVerbose(canonical_dualGeneral, true);
                    canonical_dualGeneral.printCompact(LinearProgrammingProblem::GENERAL);
                    auto [dualSolutionVerbose, dualValueVerbose] = dualSimplexSolverVerbose.solve();

                    cout << "\n------ END OF DETAILED SIMPLEX (DUAL) ------\n";
                    break;
                }
                case 3: {
                    cout << "\n\n------ DETAILED EXTREME POINTS ENUMERATION ------\n";
                    ExtremePointsSolver extremeSolverVerbose(canonical, true);
                    auto [extremeSolutionVerbose, extremeValueVerbose] = extremeSolverVerbose.solve();

                    cout << "\n------ END OF DETAILED EXTREME POINTS ------\n";
                    break;
                }
                case 4: {
                    cout << "\n\n------ PROBLEM PARAMETERS AND STATISTICS ------\n";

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

                    cout << "\nSolution statistics:\n";
                    cout << "  Simplex method (direct): " << (hasSimplex ? "SUCCESS" : "FAILED") << endl;
                    cout << "  Extreme points method: " << (hasExtreme ? "SUCCESS" : "FAILED") << endl;
                    cout << "  Dual problem solution: " << (hasDual ? "SUCCESS" : "FAILED") << endl;

                    cout << "\n------ END OF PROBLEM PARAMETERS ------\n";
                    break;
                }
                case 5: {
                    continueDetailedView = false;
                    cout << "\nExiting detailed view...\n";
                    break;
                }
                default: {
                    cout << "\nInvalid choice. Please enter a number between 1 and 5.\n";
                    break;
                }
            }

            if (continueDetailedView && detailedChoice >= 1 && detailedChoice <= 4) {
                char moreChoice;
                cout << "\nDo you want to examine another method in detail? (y/n): ";
                cin >> moreChoice;

                if (moreChoice != 'y' && moreChoice != 'Y') {
                    continueDetailedView = false;
                    cout << "\nExiting detailed view...\n";
                }
            }
        }
    }

    cout << "\n==================================================\n";
    cout << "                 SOLUTION COMPLETED\n";
    cout << "==================================================\n";

    return 0;
}

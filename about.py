#include <bits/stdc++.h>
using namespace std;

// ====== Utils ======
vector<string> split(const string &line, char delim) {
    vector<string> tokens;
    string token;
    stringstream ss(line);
    while (getline(ss, token, delim)) {
        tokens.push_back(token);
    }
    return tokens;
}

double toDouble(string s) {
    if (s.empty()) return 0;
    try {
        // remove €
        s.erase(remove(s.begin(), s.end(), '€'), s.end());
        return stod(s);
    } catch (...) {
        return 0;
    }
}

// ====== Model ======
struct LinearRegression {
    double w1 = 0, w2 = 0, b = 0;
    double lr = 0.0001;

    double predict(double x1, double x2) {
        return w1 * x1 + w2 * x2 + b;
    }

    void train(vector<vector<double>> X, vector<double> y, int epochs) {
        int n = X.size();

        for (int e = 0; e < epochs; e++) {
            double dw1 = 0, dw2 = 0, db = 0;
            double loss = 0;

            for (int i = 0; i < n; i++) {
                double x1 = X[i][0];
                double x2 = X[i][1];
                double pred = predict(x1, x2);
                double err = pred - y[i];

                loss += err * err;

                dw1 += err * x1;
                dw2 += err * x2;
                db  += err;
            }

            w1 -= lr * dw1 / n;
            w2 -= lr * dw2 / n;
            b  -= lr * db / n;

            if (e % 10 == 0)
                cout << "Epoch " << e << " Loss: " << loss / n << endl;
        }
    }
};

int main() {
    ifstream file("kl.csv");
    if (!file.is_open()) {
        cout << "Cannot open file\n";
        return 0;
    }

    string line;
    getline(file, line); // skip header

    vector<vector<double>> X;
    vector<double> y;

    int count = 0;

    while (getline(file, line)) {
        vector<string> row = split(line, ',');

        if (row.size() < 10) continue;

        try {
            // FIFA columns (approx index based dataset)
            double age = stod(row[4]);
            double overall = stod(row[8]);
            double potential = stod(row[9]);

            X.push_back({age, potential});
            y.push_back(overall);

            if (++count > 10000) break; // limit for speed
        } catch (...) {
            continue;
        }
    }

    cout << "Loaded samples: " << X.size() << endl;

    LinearRegression model;
    model.train(X, y, 200);

    cout << "\nTest prediction:\n";
    cout << "Age 25, Potential 85 => "
         << model.predict(25, 85) << endl;

    return 0;
}
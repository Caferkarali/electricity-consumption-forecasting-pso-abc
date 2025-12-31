# Electricity Consumption Forecasting: PSO vs. ABC Optimization

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research-orange)

## 📌 Project Overview
This project performs a comparative analysis of two popular meta-heuristic algorithms, **Particle Swarm Optimization (PSO)** and **Artificial Bee Colony (ABC)**, applied to a real-world regression problem.

The goal is to predict **Turkey's Net Electricity Consumption** based on economic and demographic indicators. Unlike standard machine learning approaches that use Gradient Descent, this project implements PSO and ABC algorithms **from scratch** to optimize the weights of a Linear Regression model.

## 🚀 Key Features
* **Custom Implementation:** Both PSO and ABC optimizers are coded manually (Class-based structure) without relying on black-box optimization libraries like `scikit-opt`.
* **Feature Engineering:** Includes economic data (Gross Income, Import/Export) and cyclic time features (Sine/Cosine transformation for seasonality).
* **Comparative Analysis:** Detailed comparison of both algorithms based on:
    * **Accuracy:** MSE, RMSE, MAE, and R² Score.
    * **Convergence:** Analysis of how fast the loss function minimizes over iterations.
    * **Efficiency:** Computational cost and CPU execution time.

## 📂 Dataset
The model relies on the "Electricity Data for Turkey" dataset, which includes:
* **Target Variable:** Net Electricity Consumption (kWh)
* **Features:**
    * Gross Income & Gross Production
    * Population
    * Hourly Load (MWh)
    * Import/Export (GWh)
    * Cyclic Time Features (Month Sin/Cos)

## 🧠 Methodology
The problem is modeled as a Linear Regression task:
$$y = wX + b$$

However, the optimal weights ($w$) and bias ($b$) are found using swarm intelligence techniques:

1.  **PSO (Particle Swarm Optimization):** Particles move through the search space influenced by their own best-known position ($P_{best}$) and the swarm's global best position ($G_{best}$).
2.  **ABC (Artificial Bee Colony):** Simulates the foraging behavior of honey bees with three phases (Employed, Onlooker, and Scout Bees) to escape local minima and find the global optimum.

## 🛠 Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/](https://github.com/)[YOUR_USERNAME]/electricity-consumption-forecasting-pso-abc.git
    cd electricity-consumption-forecasting-pso-abc
    ```

2.  **Install requirements:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the comparison:**
    ```bash
    python main.py
    ```

## 📊 Results & Visualization

The script generates comparative plots to visualize the performance:

### 1. Convergence Analysis
A comparison of the Mean Squared Error (MSE) reduction over iterations for both algorithms.
*(You will see the 'Yakinsama_Egrileri.png' file here after running the code)*

### 2. Prediction Accuracy
Visual comparison of the model predictions against the ground truth (Actual vs. Predicted).
*(You will see the 'Gercek_Tahmin_Karsilastirma.png' file here)*

### Performance Summary (Example)
| Algorithm | R² Score | RMSE | CPU Time |
|-----------|----------|------|----------|
| **PSO** | ~0.96 | Low | Faster |
| **ABC** | ~0.95 | Low | Slower (More Exploration) |

*Note: While PSO generally converges faster for linear problems, ABC provides robust exploration capabilities for non-convex landscapes.*

## 🤝 Contribution
Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License
This project is open-source and available under the MIT License.

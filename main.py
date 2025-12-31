import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time

# =============================================================================
# ELEKTRİK TÜKETİM TAHMİNİ - PSO vs ABC ALGORİTMA KARŞILAŞTIRMASI
# Yazar:Cafer Karalı
# Tarih: 2025
# =============================================================================

print("ELEKTRİK TÜKETİMİ TAHMİNİ - PSO vs ABC ALGORİTMA KARŞILAŞTIRMASI")
print("=" * 60)

# 1. VERİ SETİNİ YÜKLEME VE HAZIRLAMA
# -----------------------------------------------------------------------------

# Elektrik veri setini yükle
df = pd.read_excel('Electricty Data for Turkey.xlsx')

# Sütun isimlerini standartlaştır
df.columns = [col.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('.', '').strip()
              for col in df.columns]

print(f"Veri seti boyutu: {df.shape}")

# Hedef değişkeni belirle (Net Elektrik Tüketimi)
target_column = 'net_electricity_consumption_kwh'
print(f"Hedef değişken: {target_column}")

# Özellikleri seç - anlamlı ekonomik ve elektrik göstergeleri
selected_features = [
    'gross_income',
    'population',
    'load_hourly_mwh',
    'import_gwh',
    'export_gwh',
    'gross_production_gwh'
]

# Zaman serisi özellikleri ekle
df['time_index'] = range(len(df))
df['month_sin'] = np.sin(2 * np.pi * ((df.index % 12) + 1) / 12)
df['month_cos'] = np.cos(2 * np.pi * ((df.index % 12) + 1) / 12)

selected_features.extend(['time_index', 'month_sin', 'month_cos'])

print(f"Kullanılan özellik sayısı: {len(selected_features)}")
print(f"Özellikler: {selected_features}")

# Veriyi hazırla
X = df[selected_features].values
y = df[target_column].values

# Zaman serisi olduğu için sıralı bölme
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"Eğitim seti boyutu: {X_train.shape}")
print(f"Test seti boyutu: {X_test.shape}")

# Veriyi standardize et
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()


# =============================================================================
# 2. PSO (PARTICLE SWARM OPTIMIZATION) ALGORİTMASI
# -----------------------------------------------------------------------------

class PSO_Optimizer:
    """
    Particle Swarm Optimization algoritması ile lineer regresyon modeli
    """

    def __init__(self, n_particles=50, max_iter=100):
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.convergence_curve = []

    def predict(self, X, weights):
        """Lineer regresyon tahmini"""
        return np.dot(X, weights[1:]) + weights[0]

    def fit(self, X, y):
        """PSO ile model parametrelerini optimize et"""
        n_samples, n_features = X.shape
        n_dimensions = n_features + 1  # +1 bias terimi için

        # Parçacıkları rastgele başlat
        particles = np.random.uniform(-1, 1, (self.n_particles, n_dimensions))
        velocities = np.zeros((self.n_particles, n_dimensions))
        pbest_positions = particles.copy()
        pbest_scores = np.full(self.n_particles, float('inf'))
        gbest_position = None
        gbest_score = float('inf')

        print("PSO optimizasyonu başlıyor...")

        for iteration in range(self.max_iter):
            for i in range(self.n_particles):
                # Mevcut parçacık ile tahmin yap
                y_pred = self.predict(X, particles[i])
                current_score = np.mean((y - y_pred) ** 2)

                # Kişisel en iyi güncelleme
                if current_score < pbest_scores[i]:
                    pbest_scores[i] = current_score
                    pbest_positions[i] = particles[i].copy()

                # Global en iyi güncelleme
                if current_score < gbest_score:
                    gbest_score = current_score
                    gbest_position = particles[i].copy()

            # Yakınsama eğrisine kaydet
            self.convergence_curve.append(gbest_score)

            # Hız ve konum güncelleme
            w = 0.7 - (0.5 * iteration / self.max_iter)  # Dinamik atalet
            for i in range(self.n_particles):
                r1, r2 = np.random.random(2)
                cognitive_velocity = 1.5 * r1 * (pbest_positions[i] - particles[i])
                social_velocity = 1.5 * r2 * (gbest_position - particles[i])

                velocities[i] = w * velocities[i] + cognitive_velocity + social_velocity
                particles[i] += velocities[i]

            # İlerleme raporu
            if (iteration + 1) % 25 == 0:
                print(f"  Iterasyon {iteration + 1}/{self.max_iter}, MSE: {gbest_score:.6f}")

        self.best_weights = gbest_position
        print("PSO optimizasyonu tamamlandı")
        return self

    def predict_final(self, X):
        """Optimize edilmiş model ile tahmin yap"""
        return self.predict(X, self.best_weights)


# =============================================================================
# 3. ABC (ARTIFICIAL BEE COLONY) ALGORİTMASI
# -----------------------------------------------------------------------------

class ABC_Optimizer:
    """
    Artificial Bee Colony algoritması ile lineer regresyon modeli
    """

    def __init__(self, colony_size=50, max_iter=100):
        self.colony_size = colony_size
        self.max_iter = max_iter
        self.convergence_curve = []

    def predict(self, X, weights):
        """Lineer regresyon tahmini"""
        return np.dot(X, weights[1:]) + weights[0]

    def fit(self, X, y):
        """ABC ile model parametrelerini optimize et"""
        n_samples, n_features = X.shape
        n_dimensions = n_features + 1  # +1 bias terimi için

        # Besin kaynaklarını başlat
        foods = np.random.uniform(-1, 1, (self.colony_size, n_dimensions))
        fitness = np.full(self.colony_size, float('inf'))
        best_food = None
        best_fitness = float('inf')

        print("ABC optimizasyonu başlıyor...")

        # Başlangıç fitness değerlerini hesapla
        for i in range(self.colony_size):
            y_pred = self.predict(X, foods[i])
            fitness[i] = np.mean((y - y_pred) ** 2)
            if fitness[i] < best_fitness:
                best_fitness = fitness[i]
                best_food = foods[i].copy()

        self.convergence_curve.append(best_fitness)

        for iteration in range(self.max_iter):
            # Employed bee phase - çalışan arılar
            for i in range(self.colony_size):
                # Rastgele komşu seç
                k = np.random.randint(0, self.colony_size)
                while k == i:
                    k = np.random.randint(0, self.colony_size)

                # Rastgele boyut seç
                j = np.random.randint(0, n_dimensions)
                phi = np.random.uniform(-1, 1)

                # Yeni besin kaynağı oluştur
                new_food = foods[i].copy()
                new_food[j] = foods[i][j] + phi * (foods[i][j] - foods[k][j])
                new_food = np.clip(new_food, -2, 2)

                # Yeni çözümü değerlendir
                y_pred = self.predict(X, new_food)
                new_fitness = np.mean((y - y_pred) ** 2)

                # Daha iyi çözüm bulunduysa güncelle
                if new_fitness < fitness[i]:
                    foods[i] = new_food
                    fitness[i] = new_fitness
                    if new_fitness < best_fitness:
                        best_fitness = new_fitness
                        best_food = new_food.copy()

            # Onlooker bee phase - gözlemci arılar
            for i in range(self.colony_size):
                # Rastgele komşu seç
                k = np.random.randint(0, self.colony_size)
                j = np.random.randint(0, n_dimensions)
                phi = np.random.uniform(-1, 1)

                # Yeni besin kaynağı oluştur
                new_food = foods[i].copy()
                new_food[j] = foods[i][j] + phi * (foods[i][j] - foods[k][j])
                new_food = np.clip(new_food, -2, 2)

                # Yeni çözümü değerlendir
                y_pred = self.predict(X, new_food)
                new_fitness = np.mean((y - y_pred) ** 2)

                # Daha iyi çözüm bulunduysa güncelle
                if new_fitness < fitness[i]:
                    foods[i] = new_food
                    fitness[i] = new_fitness
                    if new_fitness < best_fitness:
                        best_fitness = new_fitness
                        best_food = new_food.copy()

            self.convergence_curve.append(best_fitness)

            # İlerleme raporu
            if (iteration + 1) % 25 == 0:
                print(f"  Iterasyon {iteration + 1}/{self.max_iter}, MSE: {best_fitness:.6f}")

        self.best_weights = best_food
        print("ABC optimizasyonu tamamlandı")
        return self

    def predict_final(self, X):
        """Optimize edilmiş model ile tahmin yap"""
        return self.predict(X, self.best_weights)


# =============================================================================
# 4. MODEL EĞİTİMİ VE DEĞERLENDİRME
# -----------------------------------------------------------------------------

print("\n" + "=" * 50)
print("MODEL EĞİTİM SÜRECİ")
print("=" * 50)

# PSO modelini eğit
print("\nPSO modeli eğitiliyor...")
start_time_pso = time.time()
pso_model = PSO_Optimizer(n_particles=50, max_iter=100)
pso_model.fit(X_train_scaled, y_train_scaled)
pso_time = time.time() - start_time_pso

# ABC modelini eğit
print("\nABC modeli eğitiliyor...")
start_time_abc = time.time()
abc_model = ABC_Optimizer(colony_size=50, max_iter=100)
abc_model.fit(X_train_scaled, y_train_scaled)
abc_time = time.time() - start_time_abc


# Model değerlendirme fonksiyonu
def evaluate_model(model, X_test, y_test, model_name, execution_time):
    """Model performansını değerlendir"""
    # Tahmin yap
    y_pred_scaled = model.predict_final(X_test)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

    # Performans metriklerini hesapla
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return {
        'model': model_name,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'cpu_time': execution_time,
        'predictions': y_pred
    }


# Modelleri değerlendir
print("\nModel performansları değerlendiriliyor...")
pso_results = evaluate_model(pso_model, X_test_scaled, y_test, "PSO", pso_time)
abc_results = evaluate_model(abc_model, X_test_scaled, y_test, "ABC", abc_time)

# =============================================================================
# 5. GÖRSELLEŞTİRMELER
# -----------------------------------------------------------------------------

print("\n" + "=" * 50)
print("GÖRSELLEŞTİRMELER OLUŞTURULUYOR")
print("=" * 50)

# Şekil 1: Yakınsama Eğrileri (Üst Üste)
plt.figure(figsize=(12, 6))
plt.plot(pso_model.convergence_curve, 'b-', linewidth=2, label='PSO', alpha=0.8)
plt.plot(abc_model.convergence_curve, 'r-', linewidth=2, label='ABC', alpha=0.8)
plt.title('PSO vs ABC YAKINSAMA EĞRİLERİ', fontsize=14, fontweight='bold')
plt.xlabel('İTERASYON SAYISI')
plt.ylabel('ORTALAMA KARE HATA (MSE)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('Yakinsama_Egrileri.png', dpi=300, bbox_inches='tight')
plt.show()
print("Yakınsama eğrileri grafiği kaydedildi: Yakinsama_Egrileri.png")

# Şekil 2: Gerçek vs Tahmin Eğrileri (Üst Üste)
plt.figure(figsize=(12, 6))
plt.scatter(y_test, abc_results['predictions'], alpha=0.7, color='red', s=50, label='ABC Tahminleri')
plt.scatter(y_test, pso_results['predictions'], alpha=0.7, color='blue', s=50, label='PSO Tahminleri')

# Mükemmel tahmin çizgisi
min_val = min(y_test.min(), abc_results['predictions'].min(), pso_results['predictions'].min())
max_val = max(y_test.max(), abc_results['predictions'].max(), pso_results['predictions'].max())
plt.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Mükemmel Tahmin')

plt.title('GERÇEK vs TAHMİN EDİLEN DEĞERLER\nPSO vs ABC Model Karşılaştırması', fontsize=14, fontweight='bold')
plt.xlabel('GERÇEK ELEKTRİK TÜKETİMİ (Kwh)')
plt.ylabel('TAHMİN EDİLEN TÜKETİM (Kwh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('Gercek_Tahmin_Karsilastirma.png', dpi=300, bbox_inches='tight')
plt.show()
print("Gerçek-Tahmin karşılaştırma grafiği kaydedildi: Gercek_Tahmin_Karsilastirma.png")

# =============================================================================
# 6. PERFORMANS TABLOSU
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("PERFORMANS METRİKLERİ KARŞILAŞTIRMA TABLOSU")
print("=" * 70)

# Tablo başlıkları
print(f"{'METRİK':<10} {'ABC':<15} {'PSO':<15} {'FARK':<15} {'KAZANAN':<10}")
print("-" * 70)

# Metrikleri karşılaştır
metrics = ['mse', 'rmse', 'mae', 'r2', 'cpu_time']
metric_names = ['MSE', 'RMSE', 'MAE', 'R²', 'CPU Time(s)']

for i, metric in enumerate(metrics):
    abc_val = abc_results[metric]
    pso_val = pso_results[metric]

    # Kazananı belirle
    if metric in ['mse', 'rmse', 'mae', 'cpu_time']:
        # Küçük değerler daha iyi
        diff = abc_val - pso_val
        winner = "PSO" if pso_val < abc_val else "ABC"
    else:  # R² için büyük değer daha iyi
        diff = abc_val - pso_val
        winner = "ABC" if abc_val > pso_val else "PSO"

    # Formatlama
    if metric == 'cpu_time':
        abc_str = f"{abc_val:.2f}"
        pso_str = f"{pso_val:.2f}"
        diff_str = f"{diff:.2f}"
    elif metric == 'r2':
        abc_str = f"{abc_val:.4f}"
        pso_str = f"{pso_val:.4f}"
        diff_str = f"{diff:.4f}"
    else:
        # Büyük sayıları okunabilir formatta göster
        if abc_val > 1e9:
            abc_str = f"{abc_val / 1e9:.2f}B"
            pso_str = f"{pso_val / 1e9:.2f}B"
            diff_str = f"{diff / 1e9:.2f}B"
        else:
            abc_str = f"{abc_val:,.0f}"
            pso_str = f"{pso_val:,.0f}"
            diff_str = f"{diff:,.0f}"

    print(f"{metric_names[i]:<10} {abc_str:<15} {pso_str:<15} {diff_str:<15} {winner:<10}")

# =============================================================================
# 7. DETAYLI PERFORMANS TABLOSU
# -----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("DETAYLI PERFORMANS ANALİZİ")
print("=" * 80)

print(f"{'METRİK':<25} {'ABC':<20} {'PSO':<20}")
print("-" * 80)

# MSE
print(f"{'MSE (Milyar)':<25} {abc_results['mse'] / 1e9:<20.2f} {pso_results['mse'] / 1e9:<20.2f}")

# RMSE
print(f"{'RMSE (Milyon)':<25} {abc_results['rmse'] / 1e6:<20.2f} {pso_results['rmse'] / 1e6:<20.2f}")

# MAE
print(f"{'MAE (Milyon)':<25} {abc_results['mae'] / 1e6:<20.2f} {pso_results['mae'] / 1e6:<20.2f}")

# R²
print(f"{'R² Skoru':<25} {abc_results['r2']:<20.4f} {pso_results['r2']:<20.4f}")

# CPU Time
print(f"{'CPU Süresi (s)':<25} {abc_results['cpu_time']:<20.2f} {pso_results['cpu_time']:<20.2f}")

# =============================================================================
# 8. SONUÇ ÖZETİ
# -----------------------------------------------------------------------------

print("\n" + "=" * 60)
print("SONUÇ ÖZETİ")
print("=" * 60)

print("ALGORİTMA PERFORMANS DEĞERLENDİRMESİ:")
print(f"  • PSO  R² Değeri: {pso_results['r2']:.4f} (%{pso_results['r2'] * 100:.1f} açıklama gücü)")
print(f"  • ABC  R² Değeri: {abc_results['r2']:.4f} (%{abc_results['r2'] * 100:.1f} açıklama gücü)")

print("\nHIZ KARŞILAŞTIRMASI:")
print(f"  • PSO  Çalışma Süresi: {pso_results['cpu_time']:.2f} saniye")
print(f"  • ABC  Çalışma Süresi: {abc_results['cpu_time']:.2f} saniye")

print("\nMODEL KARŞILAŞTIRMASI:")
if pso_results['r2'] > abc_results['r2'] and pso_results['cpu_time'] < abc_results['cpu_time']:
    print("  PSO algoritması hem doğruluk hem de hız açısından daha iyi performans gösterdi")
elif pso_results['r2'] > abc_results['r2']:
    print("  PSO algoritması daha doğru tahminler üretti")
elif abc_results['r2'] > pso_results['r2']:
    print("  ABC algoritması daha doğru tahminler üretti")
else:
    print("  İki algoritma da benzer doğruluk performansı gösterdi")

print("\nELEKTRİK TÜKETİMİ TAHMİNİ SONUÇLARI:")
print("  Net elektrik tüketimi tahmini için PSO ve ABC algoritmaları başarıyla uygulandı")
print("  İki algoritmanın performansı karşılaştırmalı olarak değerlendirildi")
print("  Tüm görselleştirmeler ve performans metrikleri oluşturuldu")

print("\n" + "=" * 60)
print("PSO vs ABC ALGORİTMA KARŞILAŞTIRMASI TAMAMLANDI")
print("=" * 60)
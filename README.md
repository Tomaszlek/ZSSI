# Analiza wypadków drogowych w USA

Projekt analizuje dane US Accidents i przewiduje klasę `Severity` (1–4).
Źródło: [US Accidents — Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents), plik `US_Accidents_March23.csv`.

## Uruchomienie

Środowisko projektu: Python 3.14. Zależności zapisano w `requirements.txt`.
W terminalu PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Otwórz `us_wypadki_ed.ipynb` w VS Code z rozszerzeniem Jupyter, wybierz kernel
`.venv` i wykonaj kolejno wszystkie komórki. Pierwsza komórka pobiera dane przez
kagglehub; potrzebne są dostęp do internetu, miejsce na zbiór oraz pamięć na jego
wczytanie. Przy ograniczonym dostępie Kaggle może być wymagane uwierzytelnienie.
Po wykonaniu zapisz notebook, aby zachować wyniki i wykresy.

## Zakres analizy

Notebook zawiera EDA, analizę braków i rozkładów, preprocessing, selekcję cech,
walidację krzyżową i ocenę klasyfikacji. Pipeline obejmuje imputację, skalowanie,
One-Hot Encoding i usuwanie cech stałych. Porównanie obejmuje brak selekcji,
ANOVA, ważności Random Forest oraz selekcję L1 z LinearSVC. Każdy wariant jest
oceniany na tych samych foldach; transformacje są dopasowywane wewnątrz foldów.

Domyślnie `SAMPLE_LIMIT=100_000` ogranicza próbkę modelowania, a
`FS_SAMPLE_LIMIT=20_000` ogranicza dane treningowe używane do porównania selektorów.
Ustawienie limitu na `None` włącza wszystkie dostępne rekordy odpowiedniego etapu.
EDA nadal korzysta z pełnego zbioru. Obliczenia CV mogą być czasochłonne.

Wyboru dokonuje się przez F1-macro w pięciofoldowej CV na treningu. Zwycięski
pipeline jest dopasowywany na całym treningu i oceniany na odłożonym teście.
Raport zawiera accuracy, precision, recall, F1, balanced accuracy, wyniki klas,
macierze pomyłek i porównanie z przewidywaniem najczęstszej klasy.
Końcowe podsumowanie generuje się na podstawie obliczonych wyników.

## Ograniczenia

Losowy podział nie potwierdza jakości prognoz dla przyszłych lat ani nowych regionów.
EDA obejmuje cały zbiór; test nie był całkowicie odizolowany od eksploracji danych.
Dane opisują zarejestrowane zdarzenia, a nie ekspozycję na ruch czy ryzyko wypadku.
Dobór wariantów opiera się na CV; dalszych zmian nie należy wybierać na podstawie testu.

## Sieć neuronowa i GridSearchCV

Opcjonalna sekcja na końcu notebooka stroi tf.keras.Sequential na danych projektu.
Adapter sklearn znajduje się w `keras_estimator.py`; cleanlab nie jest wymagany.
Po instalacji podstawowych zależności zainstaluj TensorFlow w zgodnym środowisku:

```powershell
python -m pip install -r requirements-neural.txt
```

W notebooku można użyć `%pip install -r requirements-neural.txt`, po czym zrestartować
kernel. Zgodność wersji Pythona sprawdź w dokumentacji instalacyjnej TensorFlow:
https://www.tensorflow.org/install/pip. Nie wszystkie wersje TensorFlow oferują
pakiety dla każdej wersji Pythona i platformy.

Uruchom preprocessing, a następnie sekcję sieci. Nie jest wymagane wcześniejsze
wykonanie kosztownej selekcji Random Forest. Domyślne 16 kombinacji oznacza 48
treningów CV i refit na próbce; później wykonywany jest trening na całym X_train.
`NN_FULL_GRID=True` włącza 96 kombinacji (288 treningów CV).
Limit `NN_SAMPLE_LIMIT` dotyczy tylko strojenia. Wyniki są w `nn_cv_results`,
`nn_test_metrics`, `nn_classification_report`, a pipeline w `nn_best_model`.
Preprocessing jest dopasowywany wewnątrz foldów, etykiety 1–4 są kodowane w adapterze,
a wagi klas wyznaczane osobno dla każdego treningu. Adapter ogranicza gęstą macierz
wejściową do 512 MiB; to limit wejścia, nie całej pamięci wymaganej przez TensorFlow.

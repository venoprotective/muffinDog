# muffinDog — Muffin vs. Chihuahua

Бинарная классификация изображений на PyTorch: сверточная нейросеть (CNN), которая отличает маффины от чихуахуа. Модель обучается с нуля, без предобученных архитектур.

<p align="center">
  <img src="muffin_vs_dog/dataTest/dog8.jpg" width="220" alt="Чихуахуа">
  <img src="muffin_vs_dog/dataTest/muffin2.jpeg" width="220" alt="Маффин">
  <br>
  <sub>Примеры изображений из локального набора dataTest</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Computer%20Vision-CNN-555555" alt="Computer Vision">
</p>

Репозиторий содержит полный цикл работы с моделью: загрузку датасета с Kaggle, предобработку изображений, обучение, валидацию, оценку на тестовой выборке и инференс с готовыми весами.

## Быстрый старт

### 1. Установка

Рекомендуется Python 3.11 и отдельное виртуальное окружение.

```bash
git clone https://github.com/venoprotective/muffinDog.git
cd muffinDog/muffin_vs_dog
python -m venv .venv
```

Активируйте окружение:

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

**CPU**

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

<details>
<summary><b>NVIDIA GPU (CUDA 12.8)</b></summary>

Вместо CPU-установки выполните следующие команды в чистом виртуальном окружении. Требуется совместимый драйвер NVIDIA.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements_gpu.txt seaborn
```

Проверка доступности CUDA:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

`seaborn` устанавливается дополнительно, поскольку он используется в `visual.py`, но отсутствует в `requirements_gpu.txt`. Если сборка CUDA 12.8 не подходит для вашей системы, выберите подходящую на [официальном сайте PyTorch](https://pytorch.org/get-started/locally/).

</details>

### 2. Запуск готовой модели

```bash
python test.py
```

Повторно обучать сеть и скачивать датасет Kaggle не нужно: веса [`cnn_weigths.pth`](muffin_vs_dog/cnn_weigths.pth) и 26 изображений (13 собак и 13 маффинов) уже находятся в репозитории.

Скрипт выводит предсказанный класс и уверенность модели (softmax, в процентах), а затем показывает изображения с реальными и предсказанными классами. Верные ответы отмечаются зелёным, ошибки — красным.

Чтобы проверить собственные изображения, добавьте их в [`dataTest/`](muffin_vs_dog/dataTest/) с именами вида `dog14.jpg` или `muffin14.png`. Поддерживаются JPG, JPEG и PNG. Число в имени используется для фильтрации, а префикс — как истинная метка.

В [`test.py`](muffin_vs_dog/test.py) можно ограничить набор изображений:

```python
ONLY_CLASS = None             # "dog", "muffin" или None — оба класса
ONLY_RANGE = range(0, 27)     # номера изображений от 0 до 26
```

## Обучение с нуля

Из каталога `muffin_vs_dog/`:

```bash
python main.py
```

Скрипт автоматически:

1. Загружает [Muffin vs Chihuahua Image Classification](https://www.kaggle.com/datasets/samuelcortinhas/muffin-vs-chihuahua-image-classification) через `kagglehub`. При первом запуске потребуется интернет.
2. Выделяет 20% исходной обучающей выборки под валидацию, оставляя отдельную тестовую выборку.
3. Обучает CNN, выводя validation loss и accuracy после каждой эпохи.
4. Показывает графики обучения, вычисляет test loss и accuracy и визуализирует до пяти правильных и пяти ошибочных предсказаний.
5. Сохраняет веса в `cnn_weigths.pth` после закрытия окон с графиками.

Устройство выбирается автоматически: CUDA при её доступности, иначе CPU. Обучение перезаписывает поставляемый файл весов после успешного завершения.

> **Примечание для CUDA:** в текущем `main.py` метки тестовой выборки переносятся на CPU, а предсказания остаются на GPU. Если запуск падает при построении итоговой визуализации из-за разных устройств, замените `all_pred.append(preds)` на `all_pred.append(preds.cpu())` в функции `test_model()`.

## Архитектура модели

Сеть реализована в [`modelCNN.py`](muffin_vs_dog/modelCNN.py). На вход поступают RGB-изображения размером 128 × 128. Каждый из трёх сверточных блоков состоит из Conv2d (ядро 3 × 3), ReLU и MaxPool2d (2 × 2).

| Слой | Размер выходного тензора без батча |
| --- | --- |
| Вход | 3 × 128 × 128 |
| Conv + ReLU + Pool | 32 × 64 × 64 |
| Conv + ReLU + Pool | 64 × 32 × 32 |
| Conv + ReLU + Pool | 128 × 16 × 16 |
| Flatten | 32 768 |
| Linear + ReLU + Dropout (0.5) | 128 |
| Linear | 2 |

На выходе — два логита для классов `dog` и `muffin`. При обучении используется Cross Entropy Loss, при инференсе softmax преобразует логиты в оценки вероятностей классов.

Предобработка включает изменение размера, преобразование в тензор и нормализацию с ImageNet mean/std. Случайное горизонтальное отражение применяется только на обучающей выборке.

## Параметры обучения

| Параметр | Значение | Где настроить |
| --- | --- | --- |
| Random seed | 67 | `settings.py` |
| Размер изображения | 128 × 128 | `settings.py` |
| Batch size | 32 | `settings.py` |
| Эпохи | 15 | `settings.py` |
| Оптимизатор | SGD | `main.py` |
| Learning rate | 0.05 | `main.py` |
| Доля валидации | 20% от train | `data.py` |
| DataLoader workers | 4 | `data.py` |

Размер входного изображения связан с размером первого полносвязного слоя. При изменении `img_size` потребуется адаптировать архитектуру и заново обучить модель.

## Структура репозитория

```text
muffinDog/
├── README.md
└── muffin_vs_dog/
    ├── dataTest/             # 26 локальных изображений для инференса
    ├── cnn_weigths.pth       # Готовые веса CNN
    ├── data.py               # Загрузка и предобработка данных
    ├── main.py               # Обучение, оценка и сохранение весов
    ├── modelCNN.py           # Архитектура сети
    ├── test.py               # Инференс на локальных изображениях
    ├── visual.py             # Графики метрик и примеры предсказаний
    ├── settings.py           # Основные гиперпараметры
    ├── requirements.txt      # Основные зависимости
    └── requirements_gpu.txt  # Дополнительные зависимости для CUDA
```

## Результаты

При обучении строятся графики train/validation loss и validation accuracy. Итоговые test loss и accuracy выводятся в консоль. Графики отображаются в окнах Matplotlib; автоматически в файлы они не сохраняются.

Фиксированные численные метрики в репозитории не опубликованы — их можно получить при запуске `main.py`. Скрипт `test.py` позволяет визуально проверить готовую модель без повторного обучения.

## Автор

Дмитрий Перегудов · [GitHub](https://github.com/venoprotective) · [Telegram](https://t.me/NeNotice9)

Лицензия: MIT (отдельный файл `LICENSE` пока отсутствует).
# Бинарная классификация изображений (Muffin vs Chihuahua) 🧁 vs 🐕 

Учебный проект по Computer Vision, в котором с нуля реализована бинарная классификация изображений на примере датасета «маффин или чихуахуа». Полностью собственный пайплайн: от автоматической загрузки данных с Kaggle до визуализации ошибок модели.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

## 📖 О проекте

Проект решает задачу **бинарной классификации изображений**: модель учится отличать маффинов от чихуахуа. Реализован полноценный пайплайн работы с данными и моделью:

1. **Загрузка данных** — датасет автоматически скачивается с Kaggle через `kagglehub`.
2. **Подготовка** — разделение на обучающую и валидационную выборки, аугментация.
3. **Обучение** — кастомная CNN-архитектура, написанная с нуля на PyTorch (без предобученных весов).
4. **Оценка** — подсчёт метрик на валидации и тесте.
5. **Визуализация** — графики лосса/точности и сетка примеров с правильными и неправильными предсказаниями.

Проект написан как учебная задача — код разбит на модули, чтобы каждый этап пайплайна было удобно изучать отдельно.

---

## 📁 Структура проекта

```
.
├── main.py            # Точка входа: запуск обучения и тестирования
├── data.py            # Загрузка датасета, аугментации, разделение на train/val
├── modelCNN.py        # Архитектура кастомной сверточной нейросети
├── visual.py          # Функции plot_train() и plot_test()
├── settings.py        # Все гиперпараметры и константы в одном месте
└── requirements.txt   # Зависимости проекта

```

---

## 🚀 Установка и запуск

### 1. Клонируем репозиторий

```bash
git clone https://github.com/venoprotective/<muffinDog>.git
cd <muffinDog>
```

### 2. Создаём виртуальное окружение (рекомендуется)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Устанавливаем зависимости

```bash
pip install -r requirements.txt
```

### 4. Настраиваем Kaggle API

Для автоматической загрузки датасета нужен токен Kaggle. Положи файл `kaggle.json` в `~/.kaggle/` (Linux/macOS) или `C:\Users\<User>\.kaggle\` (Windows).

### 5. Запускаем

```bash
python main.py
```

После завершения обучения графики сохранятся в папку `images/`.

---

## ⚙️ Гиперпараметры

Все основные параметры вынесены в файл `settings.py` для удобства экспериментов.

| Параметр | Значение | Описание |
|---|---|---|
| `SEED` | `67` | Фиксация случайности для воспроизводимости |
| `EPOCHS` | `20` | Количество эпох обучения |
| `BATCH_SIZE` | `32` | Размер батча |
| `LEARNING_RATE` | `1e-3` | Начальная скорость обучения |
| `VAL_SPLIT` | `0.2` | Доля данных под валидацию |
| `IMAGE_SIZE` | `128` | Размер входного изображения (128×128) |
| `NUM_CLASSES` | `2` | Количество классов (маффин / чихуахуа) |
| `NUM_WORKERS` | `2` | Потоки для `DataLoader` |

---

## 📊 Результаты работы

Примерные метрики на тестовой выборке:

```
Test Accuracy: ~XX%
Test Loss:     ~X.XX
```

> 💡 Точные значения зависят от количества эпох и сидов. Запусти проект и сравни свои результаты!

---

## 🛠 Планы по улучшению (TODO)

- [ ] Подключить предобученные модели (`ResNet18`, `EfficientNet`) через `torchvision.models` и сравнить с кастомной CNN.
- [ ] Добавить **Early Stopping** — останавливать обучение, если val loss не падает N эпох подряд.
- [ ] Расширить аугментации: `RandomRotation`, `ColorJitter`, `RandomAffine`.
- [ ] Подключить `TensorBoard` для интерактивного отслеживания метрик.
- [ ] Сохранять лучший чекпоинт модели (`torch.save`) и подгружать его для инференса.
- [ ] Попробовать learning rate scheduler (`StepLR`, `CosineAnnealingLR`).

---

## 📄 Лицензия

Проект распространяется под лицензией **MIT**. Подробности — в файле [LICENSE](LICENSE).

```
MIT License

Copyright (c) 2026 Перегудов Дмитрий

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction...
```

---

> 📬 Если есть вопросы или предложения — пиши в Issues или в [Telegram](https://t.me/NeNotice9).
> 🌟 Не забудь поставить ⭐, если проект оказался полезен!

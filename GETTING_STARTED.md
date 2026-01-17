# 🚀 Getting Started - Quick Setup Guide

Добро пожаловать! This is your complete guide to getting the license plate detection system running.

## 📋 Prerequisites Checklist

Before starting, make sure you have:

- [ ] Windows 10/11 with NVIDIA GPU (RTX 4060 ✓)
- [ ] Python 3.10 or higher installed
- [ ] Node.js 18 or higher installed
- [ ] CUDA 11.8+ installed (проверьте: `nvidia-smi` в командной строке)
- [ ] At least 10GB free disk space
- [ ] Internet connection for downloading models and datasets

## 🎯 Step-by-Step Setup (30-60 минут)

### Шаг 1: Проверка Python и CUDA (5 минут)

```powershell
# Открыть PowerShell в папке проекта
cd C:\Users\KALLI\Documents\GitHub\petAi

# Проверить Python
python --version
# Должно быть: Python 3.10.x или выше

# Проверить CUDA
nvidia-smi
# Должна показываться ваша RTX 4060
```

### Шаг 2: Настройка Python окружения (10 минут)

```powershell
# Перейти в папку ML сервиса
cd ml-service

# Создать виртуальное окружение
python -m venv venv

# Активировать
.\venv\Scripts\activate

# Установить PyTorch с CUDA (это займет время)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Установить остальные зависимости
pip install -r requirements.txt

# Проверить установку
python setup_check.py
```

**Ожидаемый результат:**
```
✓ Python version is compatible (3.10+)
✓ CUDA available
✓ GPU: NVIDIA GeForce RTX 4060
✓ YOLOv8 is installed
✓ OpenCV is installed
✓ FastAPI and Uvicorn are installed
```

### Шаг 3: Подготовка датасета (15-30 минут)

**Вариант A: Скачать готовый датасет (Рекомендуется для начала)**

1. Откройте: https://universe.roboflow.com/search?q=license%20plate
2. Выберите датасет с 500+ изображениями (например "Car License Plate Detection")
3. Нажмите "Download Dataset"
4. Выберите формат: **"YOLO v8"**
5. Скачайте и распакуйте в `ml-service/dataset/`

Структура должна быть:
```
ml-service/dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/ (опционально)
    ├── images/
    └── labels/
```

**Вариант B: Использовать готовый скрипт**

```powershell
# Это создаст структуру папок
python scripts/prepare_dataset.py
```

### Шаг 4: Обучение модели (2-4 часа GPU time)

```powershell
# Убедитесь что вы в ml-service с активированным venv
python train.py
```

**Что будет происходить:**
1. Скачивание предобученных весов YOLOv8 (~6MB)
2. Обучение на вашем датасете
3. Сохранение чекпоинтов каждые 10 эпох
4. Генерация графиков обучения

**Мониторинг:**
```powershell
# В другом терминале
cd ml-service
tensorboard --logdir runs/train
# Откройте http://localhost:6006
```

**Прогресс:**
```
Epoch 1/100: GPU_mem: 2.1G | box_loss: 1.234 | mAP50: 0.456
Epoch 50/100: GPU_mem: 2.1G | box_loss: 0.456 | mAP50: 0.823
Epoch 100/100: GPU_mem: 2.1G | box_loss: 0.234 | mAP50: 0.891
```

**Когда остановиться:**
- mAP50 > 0.8 (хорошо!)
- mAP50 > 0.9 (отлично!)
- Loss перестал уменьшаться (early stopping)

### Шаг 5: Запуск сервисов (10 минут)

**Терминал 1 - ML API:**
```powershell
cd ml-service
.\venv\Scripts\activate
python api/main.py

# Должно показать:
# Uvicorn running on http://0.0.0.0:8000
```

**Терминал 2 - Backend:**
```powershell
cd backend
npm install  # Первый раз
npm run start:dev

# Должно показать:
# Server running on: http://localhost:3001
```

**Терминал 3 - Frontend:**
```powershell
cd frontend
npm install  # Первый раз
npm run dev

# Должно показать:
# Local: http://localhost:5173
```

### Шаг 6: Тестирование (5 минут)

1. Откройте браузер: http://localhost:5173
2. Перетащите изображение с машиной
3. Нажмите "🔍 Detect License Plates"
4. Увидите результат с bounding box!

## 🎓 Обучение ML концепциям

Теперь когда все работает, изучите:

### 1. Основы ML (1-2 часа)
```powershell
# Откройте в браузере
ml-service/ML_CONCEPTS.md
```

Вы узнаете:
- Что такое машинное обучение
- Как работают нейронные сети
- Что такое YOLO и как он детектирует объекты
- Процесс обучения
- Метрики оценки

### 2. Детальное руководство (1-2 часа)
```powershell
ml-service/TRAINING_GUIDE.md
```

Вы узнаете:
- Подготовка данных
- Настройка гиперпараметров
- Улучшение модели
- Troubleshooting
- Advanced техники

### 3. Практика в Jupyter (2-3 часа)
```powershell
# Установить Jupyter (если еще не установлен)
pip install jupyter

# Запустить
jupyter notebook notebooks/
```

Изучите:
- `01_dataset_exploration.ipynb` - анализ данных
- Визуализация датасета
- Статистика bounding boxes

## 🔧 Возможные проблемы и решения

### Проблема: "CUDA not available"

**Решение:**
```powershell
# Проверить драйвер
nvidia-smi

# Переустановить PyTorch
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Проблема: "Out of memory"

**Решение:**
Откройте `ml-service/config.py`:
```python
class TrainingConfig:
    BATCH_SIZE = 8  # Было 16, уменьшите до 8 или 4
```

### Проблема: "No module named 'ultralytics'"

**Решение:**
```powershell
# Убедитесь что venv активирован
cd ml-service
.\venv\Scripts\activate
pip install ultralytics
```

### Проблема: Frontend не подключается к Backend

**Решение:**
1. Проверьте что все 3 сервиса запущены
2. Проверьте порты:
   - ML API: http://localhost:8000/health
   - Backend: http://localhost:3001/health
   - Frontend: http://localhost:5173

## 📚 Что дальше?

### Эксперименты для изучения:

1. **Улучшить модель:**
   ```python
   # В config.py попробуйте:
   MODEL_SIZE = "yolov8s"  # Больше модель
   EPOCHS = 200  # Больше эпох
   ```

2. **Добавить больше данных:**
   - Скачайте еще датасет
   - Объедините с текущим
   - Переобучите модель

3. **Настроить UI:**
   - Измените цвета в `frontend/src/App.css`
   - Добавьте новые компоненты
   - Кастомизируйте под себя

4. **Попробуйте другие задачи:**
   - Детекция людей
   - Детекция животных
   - Детекция объектов в вашей комнате

## 🎯 Чек-лист первого запуска

- [ ] Python 3.10+ установлен
- [ ] CUDA работает (nvidia-smi)
- [ ] Виртуальное окружение создано
- [ ] PyTorch с CUDA установлен
- [ ] setup_check.py прошел успешно
- [ ] Датасет скачан и распакован
- [ ] data.yaml существует
- [ ] Модель обучена (best.pt создан)
- [ ] ML API запущен (порт 8000)
- [ ] Backend запущен (порт 3001)
- [ ] Frontend запущен (порт 5173)
- [ ] Детекция работает!
- [ ] Прочитан ML_CONCEPTS.md
- [ ] Прочитан TRAINING_GUIDE.md

## 💡 Советы для начинающих

1. **Начните с малого:**
   - Используйте маленький датасет (200-500 изображений) для первого эксперимента
   - Используйте yolov8n (самая быстрая модель)
   - 50 эпох достаточно для первой попытки

2. **Следите за процессом:**
   - Не пугайтесь если первые эпохи показывают плохие результаты
   - Loss должен уменьшаться
   - mAP должен расти

3. **Экспериментируйте:**
   - Меняйте по одному параметру за раз
   - Записывайте результаты
   - Сравнивайте эксперименты

4. **Учитесь постепенно:**
   - День 1: Запуск и первая модель
   - День 2: Понимание концептов (ML_CONCEPTS.md)
   - День 3: Эксперименты с параметрами
   - День 4: Улучшение данных
   - День 5: Advanced техники

## 🤝 Нужна помощь?

1. Проверьте [TRAINING_GUIDE.md](ml-service/TRAINING_GUIDE.md) - раздел Troubleshooting
2. Прочитайте [ML_CONCEPTS.md](ml-service/ML_CONCEPTS.md) для понимания концептов
3. Изучите код в `ml-service/` - все хорошо закомментировано
4. Экспериментируйте! Ломать ничего не страшно, всегда можно переобучить

---

**Удачи в изучении машинного обучения! 🚀🤖**

Помните: каждый эксперт когда-то был новичком. Главное - практика и любопытство!

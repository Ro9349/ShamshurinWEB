from flask import Flask, render_template, request, jsonify
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re
import os
from datetime import datetime
import logging

# Отключаем ненужные предупреждения
logging.getLogger("transformers").setLevel(logging.ERROR)

app = Flask(__name__)

# Установите HF_TOKEN для избежания предупреждения
# os.environ["HF_TOKEN"] = "your_token_here"  # Раскомментируйте и добавьте токен

print("🔄 Загрузка модели анализа настроений...")
try:
    sentiment_analyzer = pipeline(
        "sentiment-analysis",
        model="blanchefort/rubert-base-cased-sentiment"
    )
    print("✅ Модель анализа настроений загружена")
except Exception as e:
    print(f"❌ Ошибка загрузки модели анализа: {e}")
    sentiment_analyzer = None

print("🔄 Загрузка генеративной модели...")
try:
    tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
    model = AutoModelForCausalLM.from_pretrained(
        "sberbank-ai/rugpt3medium_based_on_gpt2",
        ignore_mismatched_sizes=True  # Игнорируем несоответствия размеров
    )
    print("✅ Генеративная модель загружена")
except Exception as e:
    print(f"❌ Ошибка загрузки генеративной модели: {e}")
    tokenizer = None
    model = None


def extract_film_title(generated_text: str) -> str:
    if not generated_text:
        return ""

    # Улучшенное извлечение названия
    patterns = [
        r'«([^»]{2,100})»',  # В кавычках-елочках
        r'"([^"]{2,100})"',  # В двойных кавычках
        r'([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+)*)'  # Заглавные слова
    ]

    for pattern in patterns:
        m = re.search(pattern, generated_text)
        if m:
            return m.group(1).strip()

    return generated_text.strip().splitlines()[0][:80].strip()


def generate_recommendation(mood):
    """Генерация рекомендации фильма"""
    if tokenizer is None or model is None:
        return "Извините, модель генерации временно недоступна. Попробуйте позже."

    try:
        prompt = (f"Посоветуй только один популярный фильм для человека, у которого {mood} настроение. "
                  f"Напиши только название фильма, без описаний и комментариев.")

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,  # Используем max_new_tokens вместо max_length
            do_sample=True,
            top_p=0.7,
            temperature=0.5,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id
        )
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return extract_film_title(text[len(prompt):].strip())
    except Exception as e:
        print(f"Ошибка генерации: {e}")
        return "Не удалось сгенерировать рекомендацию"


@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""
    mood_emoji = ""
    error = ""

    if request.method == "POST":
        try:
            user_text = request.form.get("message", "").strip()

            if len(user_text) < 3:
                error = "Пожалуйста, напишите хотя бы 3 символа для анализа"
            elif sentiment_analyzer is None:
                error = "Модель анализа временно недоступна"
            else:
                # Анализ настроения
                result = sentiment_analyzer(user_text)[0]
                label = result["label"]
                confidence = result["score"]

                # Определяем настроение и эмодзи
                if label == "POSITIVE":
                    mood = "хорошее"
                    mood_emoji = "😊✨"
                elif label == "NEGATIVE":
                    mood = "плохое"
                    mood_emoji = "😔🌧️"
                else:
                    mood = "нейтральное"
                    mood_emoji = "😐🤔"

                # Генерация рекомендации
                ai_text = generate_recommendation(mood)

                recommendation = f"{mood_emoji} Настроение: {mood} (уверенность: {confidence:.1%})<br>"
                recommendation += f"🎬 Рекомендация: {ai_text}"

        except Exception as e:
            error = f"Произошла ошибка: {str(e)}"
            print(f"Error: {e}")

    return render_template("index.html",
                           recommendation=recommendation,
                           user_text=user_text,
                           error=error,
                           mood_emoji=mood_emoji)


@app.route("/api/analyze", methods=["POST"])
def analyze_api():
    """API endpoint для AJAX запросов"""
    try:
        data = request.get_json()
        text = data.get("text", "").strip()

        if len(text) < 3:
            return jsonify({"error": "Слишком короткий текст"}), 400

        result = sentiment_analyzer(text)[0]
        mood = "positive" if result["label"] == "POSITIVE" else "negative" if result[
                                                                                  "label"] == "NEGATIVE" else "neutral"

        return jsonify({
            "mood": mood,
            "confidence": result["score"],
            "recommendation": generate_recommendation(mood)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
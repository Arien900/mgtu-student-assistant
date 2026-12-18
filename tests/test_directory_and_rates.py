"""Проверка точного поиска по справочнику и таблицам стипендий."""
from types import SimpleNamespace

import pytest

from src import assistant, staff
from src.grounding import stipend_overview, stipend_query


def rate(kind, vo, spo):
    return {"text": f"Размер государственной {kind} стипендии: {vo} рублей для высшего образования "
                    f"и {spo} рублей для среднего профессионального образования.",
            "chunk_id": kind, "source_url": "https://example.test/amounts"}


@pytest.mark.parametrize("question", ["Какая у меня стипендия?", "Сколько мне платят стипухи?", "Моя стипендия"])
def test_personal_stipend_and_followup(question, monkeypatch, fake_ollama):
    chunks = [rate("академической", 910, 520), rate("социальной", 810, 410),
              {"text": "Повышенная стипендия для отдельных категорий — 8888 рублей."}]
    monkeypatch.setattr(assistant.retriever, "get_index", lambda *_: SimpleNamespace(chunks=chunks))
    result = assistant.answer_dialogue(question, [])
    assert not result["refused"] and "не вижу" in result["answer"]
    assert all(str(x) in result["answer"] for x in (910, 520, 810, 410))
    assert "8888" not in result["answer"] and len(result["sources"]) == 2
    follow = assistant.answer_dialogue("А если я в колледже?", [{"role": "user", "content": question}])
    assert "520" in follow["answer"] and "910" not in follow["answer"]
    assert not fake_ollama.chat_calls


@pytest.mark.parametrize("question", ["Когда мне придёт стипендия?", "Как оформить социальную стипендию?",
                                      "Моя повышенная стипендия", "Стипендия для 1 курса"])
def test_specific_question_not_replaced_with_overview(question):
    assert not stipend_query(question)


def test_conflicting_amounts():
    assert not stipend_overview("Какая у меня стипендия?", [rate("социальной", 300, 210),
                                                            rate("социальной", 310, 210)])


def test_named_officer_and_similar_surname(monkeypatch, fake_ollama):
    chunk = dict(area="structure", text="Проректор по развитию — Грачёв Игорь Иванович. "
                                       "Проректор по науке — Грачёва Анна Петровна.", chunk_id="r-1")
    monkeypatch.setattr(staff, "records", lambda: [])
    monkeypatch.setattr(assistant.retriever, "get_index", lambda *_: SimpleNamespace(chunks=[chunk]))
    r = assistant.answer("кто такой грачев?")
    assert r["answer"] == "Грачёв Игорь Иванович — проректор по развитию."
    assert r["sources"][0]["chunk_id"] == "r-1" and not r["refused"]
    assert not fake_ollama.chat_calls


def test_namesakes(monkeypatch):
    people = [dict(name=name, text=name) for name in ("Иванов Семён Сергеевич", "Иванов Михаил Петрович")]
    monkeypatch.setattr(staff, "records", lambda: people)
    assert "однофамильцы" in staff.lookup("Кто такой Иванов?", [])[0]
    assert staff.lookup("иванов семен", [])[1] == people[:1]
    assert staff.lookup("Иван", []) is None
    assert staff.lookup("Личный телефон Иванова", []) is None


def test_directory_has_public_evidence():
    entries = staff.records()
    assert entries and len({c["chunk_id"] for c in entries}) == len(entries)
    assert all(c["source_url"].startswith("https://magtu.ru/sveden/struct/") and c["name"] in c["text"]
               for c in entries)


def test_extract_only_published_names_and_roles():
    from scripts.build_staff import parse_people

    html = '''<div itemprop="articleBody"><table>
    <tr><td>Иванов Семён Сергеевич</td><td>Должность: доцент</td><td>тел. 123</td></tr>
    <tr><td>Орлова Анна Петровна</td><td>Учёное звание: профессор</td></tr>
    <tr><td>Иванов Семён Сергеевич и Орлова Анна Петровна</td><td>Должность: ассистент</td></tr>
    </table></div>'''
    assert parse_people(html) == {"Иванов Семён Сергеевич": "доцент", "Орлова Анна Петровна": ""}

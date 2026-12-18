# Охват базы знаний v0.2

На 18 декабря в реестре 70 записей, 59 уникальных URL. В индекс попали 68 документов по 10 темам, 240 фрагментов, 57 581 символ и 7 594 слова. Проверка объёма выполняется командой `python scripts/kb_stats.py`.

## Предварительная проверка по 50 вопросам

[Разметка v0.2](../benchmark/independent_questions_v0.2.csv) сохраняет вопросы и их порядок из [v0.1](../benchmark/independent_questions_v0.1.csv). Оценка основана на содержимом базы. Команде предстоит подтвердить её по первоисточникам. Часть вопросов пересекается с benchmark, поэтому этот список не подходит для слепого испытания модели.

| Область | Полный | Частичный | Нет | Что ограничивает ответ |
|---|---:|---:|---:|---|
| Структура | 4 | 1 | 0 | При подсчёте институтов нужно уточнить уровень образования |
| Сотрудники | 4 | 0 | 1 | Личные номера не собираем |
| Кампус | 4 | 0 | 1 | Нет маршрута до конкретного общежития |
| Расписание | 3 | 0 | 2 | Нет актуальных замен и пар группы |
| Учебный процесс | 2 | 2 | 1 | Период пересдач из объявления истёк, сроки перевода меняются |
| Документы | 4 | 0 | 1 | Не подтверждён срок выдачи справки |
| Стипендии | 4 | 1 | 0 | График выплат не определяет зачисление на карту |
| Практика | 3 | 2 | 0 | Пакет зависит от программы, кабинет Центра карьеры стоит уточнить |
| Сервисы | 3 | 0 | 2 | Не описаны настройка почты и приложение для оценок |
| Студенческая жизнь | 3 | 1 | 1 | Нет полной инструкции по записи в секцию и пароля Wi-Fi |
| **Всего** | **34** | **7** | **9** | **50 вопросов** |

Взвешенная полнота по принятой формуле составляет (34 + 0,5 × 7) / 50 = **75%**. Полный ответ доступен для 34 из 50 вопросов (68%). Прежние 69% относятся к взвешенной оценке v0.1. Разметка iq023 стала строже из-за даты объявления. Разница отражает и изменение базы, и уточнение критериев. Для проверки доказательств используйте идентификаторы из CSV и [реестр](sources.csv).

## Архивный срез

### Охват базы знаний v0.1 на 10 декабря 2026 года

Все десять тем представлены в реестре и в выгрузке. Реестр содержит 30 источников, из них 28 сохранены как локальные карточки и дают 53 фрагмента. Два архивных материала остаются в реестре и исключены из индекса.

| Тема | Источники в реестре | Локальные карточки | Фрагменты | Официальные источники | Пробелы и причины |
|---|---:|---:|---:|---|---|
| Структура вуза | 2 | 2 | 4 | [struct-0001](https://www.mtg.magtu.ru/sveden/struct.html), [struct-0002](https://www.mtg.magtu.ru/sveden/struct/instituty-fakultety-kafedry/institut-estestvoznaniya-i-standartizatsii/kafedry-instituta-estestvoznaniya-i-standartizatsii/kafedra-prikladnoj-matematiki-i-vychislitelnoj-tekhniki.html) | Собрать подчинённость и страницы остальных институтов и кафедр. |
| Преподаватели | 2 | 2 | 4 | [staff-0001](https://www.apmste.magtu.ru/sveden/employees.html), [staff-0002](https://www.mtg.magtu.ru/sveden/struct/instituty-fakultety-kafedry/institut-estestvoznaniya-i-standartizatsii/kafedry-instituta-estestvoznaniya-i-standartizatsii/kafedra-prikladnoj-matematiki-i-vychislitelnoj-tekhniki/sostav-kafedry.html) | Добавлен пример профиля и дисциплин кафедры ПМИ. Для других кафедр и групп нужны отдельные сведения. |
| Корпуса | 3 | 2 | 3 | [camp-0001](https://www.magtu.ru/139-sluzhebnaya/13194-skhema-korpusov.html), [camp-0002](https://www.magtu.ru/servisy-sajta/146-svedeniya-ob-obrazovatelnoj-organizatsii/osnovnye-svedeniya.html), [camp-0003](https://www.magtu.ru/images/brandbook/menu/brosh/spravochnik_pervokursnika_2021.pdf#page=8) | Добавлены адреса для префиксов 2 и 4. Нужно сверить остальные корпуса и входы. Карта 2021 года архивная. Общий FAQ учтён в теме «Справки» и содержит также навигацию и перевод на бюджет. |
| Расписание | 2 | 2 | 2 | [sch-0001](https://www.rihap.magtu.ru/sveden/objects/purposeeios.html), [sch-0002](https://www.magtu.ru/attachments/article/103/%D0%AD%D0%98%D0%9E%D0%A1.pdf#page=7) | В базе есть ссылки на сервисы. Пары по группам, замены и даты экзаменов не сохранены, потому что меняются. |
| Учебный процесс | 5 | 4 | 5 | [study-0001](https://www.kolokoltsev.magtu.ru/actual/fajlovyj-arkhiv/send/269-dokumenty/18898-smk-pvd-3-2-77-26-versiya-1-poryadok-organizatsii-i-provedeniya-promezhutochnoj-attestatsii-obuchayushchikhsya-v-universitete.html), [study-0002](https://www.magtu.ru/sveden/document/83-svedeniya-ob-obrazovatelnoj-organizatsii/struktura-i-organy-upravleniya-obrazovatelnoj-organizatsiej/informatsiya-o-strukturnykh-podrazdeleniyakh/upravleniya/uchebno-metodicheskoe-upravlenie.html), [study-0003](https://www.magtu.ru/servisy-sajta/fajlovyj-arkhiv/send/604-prezentatsii/12423-putevoditel-po-obrazovatelnomu-portalu.html#page=18), [study-0004](https://www.econ.magtu.ru/novosti/obyavleniya/19375-uvazhaemye-studenty.html), [study-0005](https://www.mtg.magtu.ru/actual/fajlovyj-arkhiv/send/269-dokumenty/18935-poryadok-predostavleniya-akademicheskogo-otpuska-2026.html) | Добавлены ссылки на аттестацию, пересдачи и академический отпуск. Добавлены условия перевода на бюджет и места подачи заявления. Сроки и комплект документов требуют сверки. Интерфейс портала 2020 года архивный. Общий FAQ учтён в теме «Справки» и содержит также навигацию и перевод на бюджет. |
| Справки | 3 | 3 | 11 | [docs-0001](https://magtu.ru/faq.html), [docs-0002](https://www.cdo.magtu.ru/sveden/paid_edu.html), [docs-0003](https://www.magtu.ru/sveden/struct/filial-g-beloretsk/505-svedeniya-ob-obrazovatelnoj-organizatsii/struktura-i-organy-upravleniya-obrazovatelnoj-organizatsiej/informatsiya-o-strukturnykh-podrazdeleniyakh/obshcheuniversitetskie-sluzhby/vspomogatelnye-sluzhby/tsentr-edinogo-okna.html) | Добавлены адрес и служебный телефон ЦЕО в Магнитогорске. Сроки готовности и порядок в Белорецком филиале требуют сверки. Ограничение для первокурсников на 2025 год исключено. |
| Стипендии | 3 | 3 | 6 | [stip-0001](https://www.magtu.ru/servisy-sajta/38-svedeniya-ob-obrazovatelnoj-organizatsii/stipendii-i-inye-vidy-podderzhki.html), [stip-0002](https://www.magtu.ru/vneuchebnaya-deyatelnost/otdel-po-molodezhnoj-politike/38-svedeniya-ob-obrazovatelnoj-organizatsii/stipendii-i-inye-vidy-podderzhki/8081-svedeniya-o-vidakh-stipendij.html), [stip-0003](https://www.mtg.magtu.ru/servisy-sajta/fajlovyj-arkhiv/send/680-eios/19825-smk-o-pvd-72-20-ob-obrazovatelnom-portale-universiteta.html#page=8) | Добавлен канал подачи заявлений на социальную стипендию и материальную помощь. Сроки конкурсов проверяются по объявлениям. |
| Практика | 4 | 4 | 8 | [prac-0001](https://career.magtu.ru/studentu/praktika/), [prac-0002](https://career.magtu.ru/wp-content/uploads/2023/12/smk-o-pvd-01-20.pdf), [prac-0003](https://career.magtu.ru/), [prac-0004](https://career.magtu.ru/wp-content/uploads/2025/04/organiz_spo.pdf#page=7) | Добавлено общее положение. Добавлено условие о сроке договора для программ подготовки специалистов среднего звена. Требуется уточнить детали по ВО. Адреса на страницах Центра карьеры различаются, их не включили. |
| Сервисы | 3 | 3 | 4 | [serv-0001](https://www.magtu.ru/sveden/informatizatsiya/it-resheniya/informatsionnye-resursy-i-portaly.html), [serv-0002](https://www.mtg.magtu.ru/servisy-sajta/fajlovyj-arkhiv/send/680-eios/19821-smk-o-pvd-3-2-85-26-versiya-1-elektronnaya-informatsionno-obrazovatelnaya-sreda-fgbou-vo-mgtu-im-g-i-nosova.html#page=6), [serv-0003](https://magtu.ru/sveden/objects/purposeeios.html) | Добавлены вход в Znanium, электронный журнал и зачётная книжка. Уточнить доступ к другим библиотечным ресурсам. |
| Внеучебная жизнь | 3 | 3 | 6 | [life-0001](https://www.mtg.magtu.ru/novosti/vneuchebnaya-deyatelnost/504-studencheskie-organizatsii.html), [life-0002](https://www.ojs.magtu.ru/campus.html), [life-0003](https://www.fil.magtu.ru/vneuchebnaya-deyatelnost/ob-edinennyj-sovet-obuchayushchikhsya.html) | Добавлены совет обучающихся и контакт Арт-платформы. Уточнить запись в конкретные секции и клубы. |

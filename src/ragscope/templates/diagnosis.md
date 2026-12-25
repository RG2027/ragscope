## Diagnosis

{% if not diagnosis.weak %}
No weak questions: no score is below {{ diagnosis.weak_below }}, and every question has an answer.

{% else %}
**{{ diagnosis.weak | length }} of {{ diagnosis.questions }} questions {{ 'is' if diagnosis.weak | length == 1 else 'are' }} weak:** a score is below {{ diagnosis.weak_below }}, or there is no answer.
For each one, ragscope followed the needed text from the documents to the answer. The first step that loses it is the cause.

{% endif %}
{% for note in diagnosis.notes %}
> **Note:** {{ note | md }}

{% endfor %}
{% if diagnosis.weak %}
| What went wrong | Questions | What it means |
|---|---:|---|
{% for cause, count in diagnosis.causes.items() %}
| {{ titles[cause] }} | {{ count }} | {{ meanings[cause] }} ({% for found in diagnosis.weak if found.cause == cause %}{{ found.id | md }}{{ ", " if not loop.last }}{% endfor %}) |
{% endfor %}

{% endif %}
{% if diagnosis.trial %}
{% set trial = diagnosis.trial %}
### What the test showed

{% for line in trial.verdict() %}
{% if loop.first %}**{{ line | md }}**{% else %}{{ line | md }}{% endif %}


{% endfor %}
{% for warning in trial.warnings %}
> **Careful:** {{ warning | md }}

{% endfor %}
Every change was run with all {{ trial.questions }} questions and compared with the run {{ trial.base | md }},
which has {{ trial.base_weak }} weak questions (a score below {{ trial.weak_below }}).
{% if trial.base_again %}
The diagnosed run could not be used for that, because {{ trial.base_again | md }}. So it was run again, and its scores can differ from the ones here.
{% endif %}
Spent: {{ "unknown" if trial.cost_usd is none else "$%.4f" | format(trial.cost_usd) }}{{ ", without the failed runs" if trial.errors }}.

{% if trial.variants %}
| Change |{% for label, _ in trial_lines(trial.variants[0]) %} {{ label }} |{% endfor %}

|---|{% for _ in trial_lines(trial.variants[0]) %}---|{% endfor %}

{% for variant in trial.variants %}
| {{ variant.name | md }}: {{ variant.change | md }} |{% for _, text in trial_lines(variant) %} {{ text | md }} |{% endfor %}

{% endfor %}

{% endif %}
{% for name, error in trial.errors.items() %}
{{ name | md }} failed: {{ error | md }}

{% endfor %}
{% for name, reason in trial.not_run.items() %}
{{ name | md }} was not started: {{ reason | md }}

{% endfor %}
{% endif %}
{% if diagnosis.groups %}
### What to try

{% if diagnosis.groups | selectattr("suggestions") | list %}
These are suggestions to test, not facts.
{% if not diagnosis.trial %}
To test them, use `ragscope diagnose <folder of this run> --try`. It shows the cost and asks before it starts.
{% endif %}

{% endif %}
{% for group in diagnosis.groups if group.advice or group.suggestions or group.left_out %}
**{{ titles[group.cause] }}** ({{ group.questions | join(", ") | md }})

{% if group.advice %}
{{ group.advice | md }}

{% endif %}
{% for suggestion in group.suggestions %}
{{ loop.index }}. {{ suggestion.change | md }}
   - Why: {{ suggestion.why | md }}
   - Check: {{ suggestion.check_text(group.questions | length) | md }}
{% endfor %}
{% if group.suggestions %}

{% endif %}
{% if group.left_out %}
Left out, because the search gets no better: {{ group.left_out | join("; ") | md }}

{% endif %}
{% endfor %}
{% endif %}
{% if weak %}
### Weak questions

"Sure" means that the exact text was followed. "Likely" means that a match by words or a rule of thumb was needed, so read the evidence.

{% for question in weak[:limit] %}
{% set found = question.found %}
#### {{ found.question | md }}

- **What went wrong:** {{ titles[found.cause] }}{% if question.sure %} ({{ question.sure }}){% endif %}. {{ found.reason | md }}
- **Right answer:** {{ found.reference | md }}
- **Given answer:** {{ (found.answer if found.answer is not none else "No answer") | md }}
{% for text, source, state in found.needed_text() %}
- **Needed text:** "{{ text | md }}" ({% if source %}{{ source | md }}: {% endif %}{{ state }})
{% endfor %}
{% for score in question.scores %}
- **Low score:** {{ score.name | md }} {{ score.value }}{% if score.meaning %} ({{ score.meaning | md }}){% endif %}: {{ score.reasons | join(" ") | md }}
{% endfor %}
{% if question.fix %}
- **What to try:** {{ question.fix | md }}
{% endif %}

{% endfor %}
{% if weak | length > limit %}
{{ weak | length - limit }} more weak questions are in the HTML report.

{% endif %}
{% endif %}

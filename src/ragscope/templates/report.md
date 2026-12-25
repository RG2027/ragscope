# ragscope report

{% for warning in warnings %}
> **Note:** {{ warning | md }}

{% endfor %}
Dataset: {{ runs[0].dataset.name | md }} {{ runs[0].dataset.version | md }}, {{ runs[0].dataset.questions }} questions.
Judge: {{ (runs[0].judge or "none") | md }}.

| |{% for label in labels %} {{ label | md }} |{% endfor %}

|---|{% for label in labels %}---:|{% endfor %}

{% for row in rows %}
| {{ row.label | md }} |{% for cell in row.cells %} {{ cell.text }}{% if cell.change %} ({{ cell.change }}){% endif %} |{% endfor %}

{% endfor %}

{% if settings %}
Settings that differ:

| |{% for label in labels %} {{ label | md }} |{% endfor %}

|---|{% for label in labels %}---|{% endfor %}

{% for row in settings %}
| {{ row.label | md }} |{% for cell in row.cells %} {{ cell | md }} |{% endfor %}

{% endfor %}

{% endif %}
Runs:{% for run in runs %} `{{ run.id }}`{% endfor %}


{% if diagnosis %}
{% include "diagnosis.md" %}
{% endif %}
## Questions, lowest scores first

{% for question in questions[:limit] %}
### {{ question.first.question | md }}

Reference: {{ question.first.reference | md }}

{% for label, item in question.results %}
**{{ label | md }}:** {% if item.error %}No answer. {{ item.error | md }}{% else %}{{ item.answer | md }}{% endif %}


{% for name, score in item.scores.items() %}
- {{ name | md }} **{{ "not scored" if score.value is none else "%.2f" | format(score.value) }}**: {{ (score.error or score.reason) | md }}
{% for check in score.checks if not check.passed %}
  - Not passed: {{ check.subject | md }}{% if check.reason %} ({{ check.reason | md }}){% endif %}

{% endfor %}
{% endfor %}

{% endfor %}
{% endfor %}
{% if questions | length > limit %}
{{ questions | length - limit }} more questions are in the HTML report.
{% endif %}

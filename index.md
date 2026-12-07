{#- The site's front page: ChartBook's own template (chartbook/docs_src_pipeline/
    index.md, ChartBook 0.6), with the two lists of every dataframe and file
    taken out. Their pages are listed by level under the Data page instead
    (docs_src/site/data/), so the sidebar shows "Data" and its levels, not 64
    entries. ChartBook reads this file in place of its own because it has the
    same name in the project's root. -#}
# {{pipeline_manifest.project.name}}

{% include "freshness.md" %}

Last updated: {sub-ref}`today`
{% if version %}
**A snapshot of this pipeline:** commit `{{ version.short }}`, made {{ version.made }}. Its owner declared it ready; the write-ups, the data dictionary and the data are as they were then.
{% endif %}

{% if index_toc_content %}
{{ index_toc_content }}
{% elif site_pages_list %}
```{toctree}
:maxdepth: 2
:caption: Site Pages
{{ site_pages_list | join("\n")}}
```
{% endif %}

## Table of Contents

```{toctree}
:maxdepth: 1
:caption: Notebooks 📖
{{ notebook_list | join("\n")}}
```

{% if notes_list %}
```{toctree}
:maxdepth: 1
:caption: Notes 📝
{{ notes_list | join("\n")}}
```
{% endif %}

```{toctree}
:maxdepth: 1
:caption: Pipeline Charts 📈
cb/charts.md
```

```{postlist}
:format: "{title}"
```



{% if model_file_list %}
```{toctree}
:maxdepth: 1
:caption: Pipeline Models 🤖
{{model_file_list | sort | join("\n")}}
```
{% endif %}




{% include "pipeline_dependencies.md" %}

## Pipeline Specs
{% include "pipeline_manifest.md" with context %}

{{readme_text}}
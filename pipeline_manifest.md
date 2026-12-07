{#- ChartBook's own template (chartbook/docs_src_pipeline/_templates/
    pipeline_manifest.md, ChartBook 0.6) without its "Linked Dataframes" row,
    which listed every dataframe in one cell. The Data page lists them by
    level. ChartBook reads this file in place of its own because it has the
    same name in the project's root. -#}
| Pipeline Name                   | {{pipeline_manifest.project.name}}                       |
|---------------------------------|--------------------------------------------------------|
| Pipeline ID                     | [{{pipeline_id}}]({{pipeline_page_link}})              |
{% if pipeline_manifest.project.maintainer %}| Maintainer                      | {{pipeline_manifest.project.maintainer}}               |
{% endif %}{% if pipeline_manifest.project.contributors %}| Contributors                    | {{pipeline_manifest.project.contributors | join(', ') | cell}} |
{% endif %}{% if pipeline_manifest.project.repo_url %}| Repository                     | {{pipeline_manifest.project.repo_url}}                  |
{% endif %}{% if pipeline_manifest.project.site_url %}| Pipeline Web Page               | <a href="{{pipeline_manifest.project.site_url}}">Pipeline Web Page</a> |
{% endif %}{% if show_code_updated and pipeline_manifest.source_last_modified_date %}| Date of Last Code Update        | {{pipeline_manifest.source_last_modified_date}}           |
{% endif %}{% if pipeline_manifest.project.os_compatibility %}| OS Compatibility                | {% if pipeline_manifest.project.os_compatibility is string %}{{pipeline_manifest.project.os_compatibility}}{% else %}{{pipeline_manifest.project.os_compatibility | join(', ') | cell}}{% endif %} |
{% endif %}
{% if pipeline_manifest.project.build %}
**Build Commands:**
```
{{pipeline_manifest.project.build}}
```
{% endif %}

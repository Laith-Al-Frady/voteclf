from pathlib import Path

from voteclf.xml_import import config_from_xml

SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<process>
  <operator class="process">
    <parameter key="random_seed" value="2001"/>
    <operator class="map">
      <list key="value_mappings">
        <parameter key="1" value="Walking"/>
        <parameter key="5" value="Standing"/>
      </list>
    </operator>
    <operator class="remove_correlated_attributes">
      <parameter key="correlation" value="0.99"/>
    </operator>
    <operator class="weight_by_uncertainty">
      <parameter key="number_of_bins" value="8"/>
    </operator>
    <operator class="select_by_weights">
      <parameter key="weight" value="0.03"/>
    </operator>
    <operator class="featselext:feature_quantile_filter">
      <parameter key="percentage" value="0.01"/>
    </operator>
    <operator class="support_vector_machine_libsvm">
      <parameter key="kernel_type" value="poly"/>
      <parameter key="degree" value="3"/>
      <parameter key="gamma" value="0.05"/>
      <parameter key="C" value="128.0"/>
    </operator>
    <operator class="h2o:generalized_linear_model">
      <parameter key="alpha" value="0.1"/>
      <parameter key="lambda" value="1.0E-4"/>
      <parameter key="add_intercept" value="false"/>
    </operator>
    <operator class="prules:lvq">
      <parameter key="Number of neurons" value="50"/>
      <parameter key="Iterations" value="55"/>
      <parameter key="Alpha" value="0.08"/>
      <parameter key="numerical_measure" value="EuclideanDistance"/>
    </operator>
  </operator>
</process>
"""


def test_xml_import(tmp_path: Path):
    path = tmp_path / "process.xml"
    path.write_text(SAMPLE, encoding="utf-8")
    cfg = config_from_xml(path)
    assert cfg["seed"] == 2001
    assert cfg["preprocess"]["uncertainty_bins"] == 8
    assert cfg["preprocess"]["quantile_percentage"] == 0.01
    assert cfg["svm"]["degree"] == 3
    assert cfg["glm"]["alpha"] == 0.1
    assert cfg["glm"]["intercept"] is False
    assert cfg["lvq"]["neurons"] == 50
    assert cfg["lvq"]["measure"] == "euclidean"
    assert cfg["class_map"]["1"] == "Walking"
    assert cfg["class_order"] == "first_seen"

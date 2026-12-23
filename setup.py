from setuptools import setup

package_name = "guardian_patrol"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    package_data={package_name: ["fall_model.json"]},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", ["config/patrol.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="weedain03",
    maintainer_email="117344067+weedain03@users.noreply.github.com",
    description="ArUco localization, waypoint patrol and learned fall detection",
    entry_points={
        "console_scripts": [
            "patrol = guardian_patrol.patrol_node:main",
            "fall = guardian_patrol.fall_node:main",
        ],
    },
)

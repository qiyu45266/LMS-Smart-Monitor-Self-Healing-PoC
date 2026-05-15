"""
Anonymous LMS workload generator.

We deliberately avoid the user-creation bootstrap dance: under stress-based
seeded faults, the predictive signal is dominated by resource saturation,
not by application semantics. The thesis-time workload should add
authenticated student sessions on top of this.
"""
from __future__ import annotations
import random
from locust import HttpUser, task, between


class AnonymousStudent(HttpUser):
    wait_time = between(1, 4)

    @task(6)
    def front_page(self):
        self.client.get("/", name="/")

    @task(4)
    def login_form(self):
        self.client.get("/login/index.php", name="/login/index.php")

    @task(3)
    def course_search(self):
        q = random.choice(["math", "data", "intro", "test", "physics", "ai"])
        self.client.get(f"/course/search.php?q={q}", name="/course/search.php")

    @task(3)
    def theme_assets(self):
        # touches PHP cache + static handler
        self.client.get("/theme/boost/pix/favicon.ico", name="/theme/.../favicon.ico")
        self.client.get("/theme/styles.php/boost/1/all", name="/theme/styles.php")

    @task(2)
    def site_news(self):
        self.client.get("/mod/forum/index.php", name="/mod/forum/index.php")

    @task(1)
    def calendar(self):
        self.client.get("/calendar/view.php", name="/calendar/view.php")

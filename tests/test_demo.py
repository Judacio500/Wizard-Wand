import unittest
from fastapi.testclient import TestClient
from front.server import app, estado, historial, lock


class DemoTest(unittest.TestCase):
    def setUp(self):
        with lock:
            estado.update(estado="REPOSO", contador=0, ultimo=None)
            historial.clear()
        self.client = TestClient(app)

    def test_demo(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        spells = self.client.get("/api/hechizos").json()
        self.assertEqual([s["id"] for s in spells], list(range(1, 17)))
        self.assertEqual(self.client.post("/estado", json={"codigo": 255}).status_code, 200)
        self.assertEqual(self.client.get("/api/ultimo").json()["estado"], "ACTIVACION")
        event = {"id": 1, "confianza": 100, "latencia_ms": 0,
                 "acel_max_g": 0, "omega_max_rad_s": 0, "origen": "simulacion"}
        self.assertEqual(self.client.post("/hechizo", json=event).status_code, 200)
        latest = self.client.get("/api/ultimo").json()
        self.assertEqual(latest["contador"], 1)
        self.assertEqual(latest["ultimo"]["nombre"], spells[0]["nombre"])
        self.assertEqual(latest["ultimo"]["origen"], "simulacion")
        self.assertEqual(len(latest["historial"]), 1)
        self.assertEqual(self.client.post("/hechizo", json={**event, "id": 17}).status_code, 422)


if __name__ == "__main__":
    unittest.main()

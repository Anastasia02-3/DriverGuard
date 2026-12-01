import json

import pytest

from driverguard import speed as sp


def nmea(body: str) -> str:
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"${body}*{c:02X}"


def test_rmc_knots_to_kmh():
    line = nmea("GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W")
    assert sp.parse_nmea_speed(line) == pytest.approx(22.4 * 1.852, abs=1e-6)


def test_rmc_void_status_rejected():
    assert sp.parse_nmea_speed(nmea("GPRMC,123519,V,,,,,,,230394,,")) is None


def test_vtg_kmh_field():
    line = nmea("GNVTG,054.7,T,034.4,M,005.5,N,010.2,K,A")
    assert sp.parse_nmea_speed(line) == pytest.approx(10.2)


def test_vtg_falls_back_to_knots():
    line = nmea("GPVTG,054.7,T,034.4,M,005.5,N,,K,A")
    assert sp.parse_nmea_speed(line) == pytest.approx(5.5 * 1.852)


def test_bad_checksum_and_garbage():
    good = nmea("GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W")
    bad = good[:-2] + ("00" if not good.endswith("00") else "11")
    assert sp.parse_nmea_speed(bad) is None
    for junk in ("", "hello", "$GP", "$GPGGA,1,2,3", "$GPRMC,1,A,,,,,abc,,,,"):
        assert sp.parse_nmea_speed(junk) is None


def test_nmea_without_checksum_accepted():
    assert sp.parse_nmea_speed("$GPVTG,0,T,0,M,0,N,36.0,K") == pytest.approx(36.0)


@pytest.mark.parametrize("resp,val", [("41 0D 3C\r\r>", 60), ("010D\r41 0D 00 \r>", 0), ("410DFF", 255),
                                      ("SEARCHING...\r41 0D 1E\r>", 30)])
def test_obd_parse(resp, val):
    assert sp.parse_obd_speed(resp) == val


@pytest.mark.parametrize("resp", ["NO DATA\r>", "", "41 0C 1A F8", "410D", "UNABLE TO CONNECT"])
def test_obd_parse_invalid(resp):
    assert sp.parse_obd_speed(resp) is None


def test_gpsd_tpv():
    line = json.dumps({"class": "TPV", "mode": 3, "speed": 25.0})
    assert sp.parse_gpsd_tpv(line) == pytest.approx(90.0)
    assert sp.parse_gpsd_tpv(json.dumps({"class": "TPV", "mode": 1, "speed": 25.0})) is None
    assert sp.parse_gpsd_tpv(json.dumps({"class": "SKY"})) is None
    assert sp.parse_gpsd_tpv("not json") is None


def test_provider_filters_outlier_and_follows_trend():
    p = sp.SpeedProvider()
    t = 0.0
    for i in range(30):
        t = i * 0.2
        p.push(60.0, t)
    p.push(190.0, t + 0.2)                      # одиночний викид
    r = p.read(t + 0.25)
    assert 55 < r.kmh < 65
    for k in range(1, 6):                       # швидкість справді змінилась, фільтр перезапускається
        p.push(100.0, t + 0.4 + k * 0.2)
    assert p.read(t + 1.5).kmh > 85


def test_provider_stale_data_invalid():
    p = sp.SpeedProvider(max_valid_age_s=2.0)
    p.push(50.0, 0.0)
    assert p.read(1.0).ok and p.read(1.0).kmh is not None
    r = p.read(5.0)
    assert not r.ok and r.kmh is None


def test_provider_rejects_nonsense():
    p = sp.SpeedProvider()
    for bad in (float("nan"), -5.0, 1e6, float("inf")):
        p.push(bad, 0.0)
    assert not p.read(0.1).ok


def test_trip_distance_integration():
    p = sp.SpeedProvider()
    t = 0.0
    for i in range(1000):
        t = i * 0.1
        p.push(72.0, t)
        p.read(t)
    r = p.read(t + 0.01)
    assert r.trip_km == pytest.approx(72.0 * 99.9 / 3600.0, rel=0.05)
    assert r.max_kmh == pytest.approx(72.0, abs=1.0)


def test_sim_speed_reasonable_and_deterministic_profile():
    clock = [0.0]
    s = sp.SimulatedSpeed(time_fn=lambda: clock[0])
    vals = []
    for i in range(2300):
        clock[0] = i * 0.1
        vals.append(s.read().kmh or 0.0)
    assert max(vals) < 130 and max(vals) > 80 and min(vals) >= 0


def test_manual_speed_clamped():
    m = sp.ManualSpeed()
    m.adjust(-50)
    assert m.value == 0
    m.adjust(1000)
    assert m.value == 250


def test_csv_replay(tmp_path):
    f = tmp_path / "trip.csv"
    f.write_text("t,speed_kmh\n0,0\n10,100\n20,100\n")
    s = sp.CsvReplaySpeed(str(f))
    r = s.read(100.0)
    s.read(105.0)
    r = s.read(105.0)
    assert r.kmh is not None and 30 < r.kmh <= 100


def test_factory():
    assert isinstance(sp.make_speed_provider("none"), sp.NoSpeed)
    assert isinstance(sp.make_speed_provider("sim"), sp.SimulatedSpeed)
    assert isinstance(sp.make_speed_provider("manual"), sp.ManualSpeed)
    g = sp.make_speed_provider("gps:COM5:4800")
    assert (g.port, g.baud) == ("COM5", 4800)
    o = sp.make_speed_provider("obd:COM6")
    assert o.baud == 38400
    u = sp.make_speed_provider("udp:10110")
    assert u.port == 10110 and u.mode == "udp"
    t = sp.make_speed_provider("tcp:192.168.0.5:2947")
    assert t.host == "192.168.0.5" and t.port == 2947
    assert isinstance(sp.make_speed_provider("gpsd"), sp.GpsdSpeed)
    with pytest.raises(ValueError):
        sp.make_speed_provider("bogus:1")
    with pytest.raises(ValueError):
        sp.make_speed_provider("gps")


def test_optical_flow_estimates_scroll_speed():
    import cv2
    import numpy as np
    rng = np.random.default_rng(0)
    road = (rng.random((600, 320)) * 255).astype(np.uint8)
    road = cv2.GaussianBlur(road, (5, 5), 0)
    prev = road[0:240]
    shift = 6
    cur = road[shift:shift + 240]       # зображення "тече" вгору на 6 px, отже потік 6 px
    flow = sp.OpticalFlowSpeed.flow_px_s(prev, cur, dt=0.1)
    assert flow == pytest.approx(shift / 0.1, rel=0.15)

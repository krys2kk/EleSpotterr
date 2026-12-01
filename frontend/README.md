# EleSpotter - mobile app

Flutter app: take a photo or pick one from the gallery, send it to the EleSpotter server and see
the detected components drawn on the photo. Tap a box for details (type, value or marking,
technology, resistor bands, warning about an inaccurate reading).

| File | Purpose |
|---|---|
| `lib/main.dart` | app start, theme |
| `lib/screens/home_screen.dart` | camera / gallery choice, sending the photo |
| `lib/screens/result_screen.dart` | photo with boxes and resistor axes, details dialog |
| `lib/models/component.dart` | `Component` and `BoundingBox` parsed from the server response |
| `lib/services/camera_service.dart` | photo from the camera or the gallery (`image_picker`) |
| `lib/services/api_service.dart` | `POST /identify` and response parsing |

## Running

Start the server first (see the main [README](../README.md)), then:

```
flutter pub get
flutter run
```

The server address is set in `lib/services/api_service.dart`: `http://10.0.2.2:8000` is the host
computer as seen from the Android emulator. For a physical phone change it to the server's address
in the local network.

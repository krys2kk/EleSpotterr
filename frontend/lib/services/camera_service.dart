import 'package:flutter/foundation.dart';
import 'package:image_picker/image_picker.dart';

class CameraService {
  CameraService({ImagePicker? picker}) : _picker = picker ?? ImagePicker();

  final ImagePicker _picker;

  /// Opens the device camera and returns the captured image, or null
  /// if the user cancels or an error occurs.
  Future<XFile?> takePhoto() async {
    try {
      final image = await _picker.pickImage(source: ImageSource.camera);
      return image;
    } catch (e, stack) {
      debugPrint('CameraService.takePhoto error: $e\n$stack');
      return null;
    }
  }

  /// Lets the user pick an image from the gallery.
  Future<XFile?> selectImageFromGallery() async {
    try {
      final image = await _picker.pickImage(source: ImageSource.gallery);
      return image;
    } catch (e, stack) {
      debugPrint('CameraService.selectImageFromGallery error: $e\n$stack');
      return null;
    }
  }

  // NIEUZYWANE: nigdzie nie wywolywane (wymagalo pakietu flutter_image_compress)
  // /// Compresses the given image and returns the resulting bytes.
  // /// Adjust [quality], [minWidth] and [minHeight] to tune size vs quality.
  // Future<Uint8List?> compressImage(
  //   XFile file, {
  //   int quality = 70,
  //   int minWidth = 1080,
  //   int minHeight = 1080,
  // }) async {
  //   try {
  //     final result = await FlutterImageCompress.compressWithFile(
  //       file.path,
  //       quality: quality,
  //       minWidth: minWidth,
  //       minHeight: minHeight,
  //     );
  //     return result;
  //   } catch (e, stack) {
  //     debugPrint('CameraService.compressImage error: $e\n$stack');
  //     return null;
  //   }
  // }

  // NIEUZYWANE: nigdzie nie wywolywane (upload idzie przez MultipartFile.fromPath)
  // /// Returns a stream of chunks for the given image file.
  // /// Useful when you need to upload the image in pieces.
  // Stream<Uint8List> getImageStream(
  //   XFile file, {
  //   int chunkSize = 64 * 1024,
  // }) async* {
  //   final sourceFile = File(file.path);
  //   if (!await sourceFile.exists()) {
  //     return;
  //   }
  //
  //   final totalLength = await sourceFile.length();
  //   final raf = sourceFile.openSync(mode: FileMode.read);
  //
  //   try {
  //     int offset = 0;
  //     while (offset < totalLength) {
  //       final remaining = totalLength - offset;
  //       final bytesToRead = remaining < chunkSize ? remaining : chunkSize;
  //       final chunk = raf.readSync(bytesToRead);
  //       yield Uint8List.fromList(chunk);
  //       offset += bytesToRead;
  //     }
  //   } catch (e, stack) {
  //     debugPrint('CameraService.getImageStream error: $e\n$stack');
  //   } finally {
  //     await raf.close();
  //   }
  // }
}

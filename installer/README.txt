FACE QUARANTINE
Finds photos and videos of one person and sets them aside so you can delete them.

INSTALL (once, needs internet)
  1. Extract this whole zip.
  2. Windows: double-click install.bat
     If Windows shows "Windows protected your PC", choose More info, then Run anyway.
     Linux:   open a terminal in this folder and run:  bash install.sh
  It downloads Python, OpenCV and the face model into a private folder (allow about
  2 GB). It ends with "Installation successful".

USE (works offline)
  Windows: double-click start.bat
  Linux:   bash start.sh   (or "Face Quarantine" in the applications menu)
  Your browser opens. Keep the black window open while you use the app.

  1. Add 4-5 clear photos of the same person.
  2. Add the folders to search.
  3. Start the scan. You can stop and continue later.
  4. Check the results. Untick wrong ones, then move the rest to quarantine.
  5. Look in the "_face_quarantine" folder inside each folder you searched.
     Then either put everything back or delete permanently.

GOOD TO KNOW
  - Try one small folder first. No face recognition is perfect: relatives can be
    confused, and turned-away, covered or tiny faces can be missed.
  - Nothing is deleted until you type DELETE.
  - Photos are never uploaded. After installation the app does not need internet.
  - Linux with photos on an old Windows drive: if the app says it cannot write,
    start Windows, turn off Fast Startup, shut down fully and try again.
  - A big library can take many hours the first time. Later scans are much faster.
  - The face model is licensed for non-commercial use.

UNINSTALL
  First put back or delete quarantined files in the app. Then delete this folder and:
  Windows: %LOCALAPPDATA%\FaceQuarantine
  Linux:   ~/.local/share/face-quarantine
           ~/.local/share/applications/face-quarantine.desktop
  That folder also holds the face data the app remembered about your photos.

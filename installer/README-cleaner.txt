PHOTO CLEANER (Linux)
Finds every photo and video of one person on this computer and deletes them.

*** THERE IS NO UNDO. Have a backup, and unplug it before you start. ***

RUN
  Extract this whole zip, open a terminal in this folder and run:  bash run.sh
  If Face Quarantine is already installed, it reuses that and its finished scans.
  Otherwise it first installs everything (needs internet, about 2 GB).

  1. Add 3 or more clear photos where the person is ALONE. Crop anyone else out.
     Check that every face shown is the right person.
  2. Type DELETE and press "Start deleting". It asks nothing after that.
  Keep the terminal window open and the computer plugged in. If it stops for any
  reason, run it again and press Continue.

WHAT IT DOES
  - Searches your home folder and every drive that is open, including the trash and
    app folders. Linux's own system folders are skipped.
  - Clear matches are deleted for good, also when other people are in the photo.
  - Doubtful matches go to a "_set_aside" folder on the same drive. The app lets you
    put them back or delete them all.
  - Every deleted file is listed in ~/.local/share/face-quarantine/logs
    so that you can find it in a backup.
  - Everything happens on this computer. Nothing is uploaded.

WHAT IT CANNOT DO
  - Be perfect. It can miss turned-away, covered, blurred or tiny faces, and it can
    confuse people who look alike.
  - Look inside zip files, PDFs, chat histories, RAW photos or system snapshots.
  - Remove copies on phones or online. If a folder syncs to the cloud, deleting a file
    here may delete the online copy too.

The face model is licensed for non-commercial use.

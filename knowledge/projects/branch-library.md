# Branch Library

Category: Web Development

Cooperative web app for collaborative text editing with a Git-inspired version control system for user-generated content. Written in Flask with a SQLite backend.

Technologies: Python, Flask, SQL, Data Modeling

## Purpose

My crack at a simple application designed to emulate the Git workflow adopted for traditional authors. Users can create accounts, create content, edit other users' content, and browse existing libraries. Written in Python using Flask for the UI and back-end, and SQLite for the app database. Browse the embedded app below.

## User Version Control Flow

Users can edit and submit merge requests on other user content. Forks of stories can also be made and versioned individually.

(Image: User version control system flowchart)

## Database Design

Implemented using SQLite. The schema covers user credentials, stories, versions, and merge requests — enabling both the version control system and secure user authentication.

(Image: Branch Library database schema diagram)

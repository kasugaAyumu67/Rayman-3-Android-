//! The game's input actions: what makes each one happen.
//!
//! An action (`Action_Sauter`, `Key_Sauter`, `Pad_Sauter`, `Action_Helico`...)
//! is validated by a small formula over keys, pad buttons, sticks, the mouse
//! and other actions, stored as keywords in prefix order. A function keyword
//! has `0xF000 | index` as its code; the raw keywords after it are its
//! arguments (a key code, a pad and a button, the address of another
//! action...). Function indices (the order is the engine's):
//!
//! ```text
//! 1 And  2 Or  3 Not                         (sub-formulas)
//! 4..7   key: just pressed, just released, pressed, released   (key code)
//! 8..11  action: just validated, just invalidated, validated, invalidated
//! 12..15 pad, 20..23 joystick, 24..27 joystick or pad: just pressed, just
//!        released, pressed, released         (pad number, button)
//! 16     joystick axis value                 (pad, axis 4 x / 5 y, min, max)
//! 17..19 joystick angle, true norm, corrected norm  (5 raw)
//! 28, 29 mouse axis value, position          (3 raw)
//! 30..32 mouse: just pressed, just released, pressed  (button)
//! 33     sequence (typed cheat codes): length, then that many
//!        34/35 sequence key (key code) or 36/37 sequence pad (2 raw)
//! ```
//!
//! Key codes are DirectInput scan codes: the PC game's default keys are in
//! the `Key_` actions (`Key_Sauter` is C, 46; `Key_Tirer` space, 57).

use crate::level::fix::Keyword;
use crate::level::memory::Ptr;
use crate::{Error, Result};

/// When a key, button or action counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    Pressed,
    Released,
    JustPressed,
    JustReleased,
}

impl Edge {
    /// The edge of a function index within its group of four (just pressed,
    /// just released, pressed, released).
    fn of(index: u8, first: u8) -> Edge {
        match index - first {
            0 => Edge::JustPressed,
            1 => Edge::JustReleased,
            2 => Edge::Pressed,
            _ => Edge::Released,
        }
    }

    /// Whether it holds for something down `now` and down `before`.
    pub fn holds(self, now: bool, before: bool) -> bool {
        match self {
            Edge::Pressed => now,
            Edge::Released => !now,
            Edge::JustPressed => now && !before,
            Edge::JustReleased => !now && before,
        }
    }
}

/// What validates an input action.
#[derive(Debug, Clone, PartialEq)]
pub enum Binding {
    And(Box<Binding>, Box<Binding>),
    Or(Box<Binding>, Box<Binding>),
    Not(Box<Binding>),
    /// A key, by DirectInput scan code.
    Key(u16, Edge),
    /// Another action, by address.
    Action(Ptr, Edge),
    /// A button of a pad (or of a joystick).
    Pad { pad: u16, button: u16, edge: Edge },
    /// A stick axis (4 across, 5 along) with the range it reports.
    Axis { pad: u16, axis: u16, min: i16, max: i16 },
    Mouse(u16, Edge),
    /// Typed sequences, mouse axes and stick angles: not played here.
    Other(u8),
}

impl Binding {
    /// Reads a binding from an action's keywords; `None` for an action
    /// with none (the engine's debug actions).
    pub fn parse(keywords: &[Keyword]) -> Result<Option<Binding>> {
        if keywords.is_empty() {
            return Ok(None);
        }
        let mut at = 0;
        let b = parse(keywords, &mut at)?;
        if at != keywords.len() {
            return Err(Error::Format(format!("input binding: {} of {} keywords read", at, keywords.len())));
        }
        Ok(Some(b))
    }
}

fn raw(k: &[Keyword], at: &mut usize) -> Result<Keyword> {
    let w = *k.get(*at).ok_or_else(|| Error::Format("input binding ends early".into()))?;
    *at += 1;
    Ok(w)
}

fn parse(k: &[Keyword], at: &mut usize) -> Result<Binding> {
    let head = raw(k, at)?;
    if head.code & 0xF000 != 0xF000 {
        return Err(Error::Format(format!("input binding: {:#x} is not a function", head.code)));
    }
    let index = (head.code & 0xFF) as u8;
    let sub = |at: &mut usize| parse(k, at).map(Box::new);
    Ok(match index {
        1 => Binding::And(sub(at)?, sub(at)?),
        2 => Binding::Or(sub(at)?, sub(at)?),
        3 => Binding::Not(sub(at)?),
        4..=7 => Binding::Key(raw(k, at)?.code, Edge::of(index, 4)),
        8..=11 => {
            let w = raw(k, at)?;
            let target = w.pointer.ok_or_else(|| Error::Format("input binding: an action that is not a pointer".into()))?;
            Binding::Action(target, Edge::of(index, 8))
        }
        12..=15 | 20..=27 => {
            let first = index - (index - 12) % 4;
            let (pad, button) = (raw(k, at)?.code, raw(k, at)?.code);
            Binding::Pad { pad, button, edge: Edge::of(index, first) }
        }
        16 => {
            let (pad, axis) = (raw(k, at)?.code, raw(k, at)?.code);
            let (min, max) = (raw(k, at)?.code as i16, raw(k, at)?.code as i16);
            Binding::Axis { pad, axis, min, max }
        }
        17..=19 => {
            for _ in 0..5 {
                raw(k, at)?;
            }
            Binding::Other(index)
        }
        28 | 29 => {
            for _ in 0..3 {
                raw(k, at)?;
            }
            Binding::Other(index)
        }
        30..=32 => Binding::Mouse(raw(k, at)?.code, Edge::of(index, 30)),
        33 => {
            let length = raw(k, at)?.code;
            for _ in 0..length {
                parse(k, at)?;
            }
            Binding::Other(index)
        }
        34 | 35 => {
            raw(k, at)?;
            Binding::Other(index)
        }
        36 | 37 => {
            raw(k, at)?;
            raw(k, at)?;
            Binding::Other(index)
        }
        _ => Binding::Other(index),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::memory::FileId;

    fn function(index: u16) -> Keyword {
        Keyword { code: 0xF000 | index, value: (0xF000 | index) as i32, pointer: None }
    }
    fn number(n: u16) -> Keyword {
        Keyword { code: n, value: n as i32, pointer: None }
    }

    #[test]
    fn a_binding_reads_in_prefix_order() {
        let key_jump = Ptr::new(FileId::Fix, 0x96c);
        // Or(ActionValidated(Key_Sauter), JoystickOrPadPressed(0, 14))
        let words = [function(2), function(10), Keyword { code: 0x96c, value: 0x96c, pointer: Some(key_jump) }, function(26), number(0), number(14)];
        let b = Binding::parse(&words).unwrap().unwrap();
        assert_eq!(b, Binding::Or(Box::new(Binding::Action(key_jump, Edge::Pressed)), Box::new(Binding::Pad { pad: 0, button: 14, edge: Edge::Pressed })));
        // a stick axis with its range, the minimum as a signed number
        let words = [function(16), number(0), number(4), number(65426), number(110)];
        assert_eq!(Binding::parse(&words).unwrap(), Some(Binding::Axis { pad: 0, axis: 4, min: -110, max: 110 }));
        // keys come in fours: just pressed, just released, pressed, released
        assert_eq!(Binding::parse(&[function(4), number(57)]).unwrap(), Some(Binding::Key(57, Edge::JustPressed)));
        assert_eq!(Binding::parse(&[function(7), number(57)]).unwrap(), Some(Binding::Key(57, Edge::Released)));
        // what is left over is an error
        assert!(Binding::parse(&[function(6), number(57), number(1)]).is_err());
        assert_eq!(Binding::parse(&[]).unwrap(), None);
    }
}

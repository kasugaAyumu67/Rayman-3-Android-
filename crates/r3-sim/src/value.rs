//! The values scripts compute with.

use std::sync::Arc;

use glam::Vec3;
use r3_data::level::ai::{DsgType, DsgValue};
use r3_data::level::memory::Ptr;

/// What an expression gives. Characters, states, behaviours, waypoints and
/// graphs are [`Value::Ptr`]s: where they are in the level's memory, which is
/// how the game names them too.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// What procedures and unknown things give.
    Void,
    Bool(bool),
    Int(i32),
    Float(f32),
    Vector(Vec3),
    Ptr(Option<Ptr>),
    Text(Arc<str>),
    /// An array variable.
    Array(Vec<Value>),
}

impl Value {
    pub const NOBODY: Value = Value::Ptr(None);

    pub fn text(s: &str) -> Value {
        Value::Text(Arc::from(s))
    }

    pub fn truthy(&self) -> bool {
        match self {
            Value::Void => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Vector(v) => *v != Vec3::ZERO,
            Value::Ptr(p) => p.is_some(),
            Value::Text(t) => !t.is_empty(),
            Value::Array(a) => !a.is_empty(),
        }
    }

    pub fn int(&self) -> i32 {
        match self {
            Value::Bool(b) => *b as i32,
            Value::Int(i) => *i,
            Value::Float(f) => *f as i32,
            _ => 0,
        }
    }

    pub fn float(&self) -> f32 {
        match self {
            Value::Bool(b) => *b as i32 as f32,
            Value::Int(i) => *i as f32,
            Value::Float(f) => *f,
            _ => 0.0,
        }
    }

    pub fn vector(&self) -> Vec3 {
        match self {
            Value::Vector(v) => *v,
            _ => Vec3::ZERO,
        }
    }

    pub fn ptr(&self) -> Option<Ptr> {
        match self {
            Value::Ptr(p) => *p,
            _ => None,
        }
    }

    pub fn is_number(&self) -> bool {
        matches!(self, Value::Bool(_) | Value::Int(_) | Value::Float(_))
    }

    /// Whether two values are the same, as `==` in a script: numbers by value
    /// (an integer 1 equals the real 1), everything else by kind and content.
    pub fn same(&self, other: &Value) -> bool {
        match (self, other) {
            (a, b) if a.is_number() && b.is_number() => a.float() == b.float(),
            (Value::Ptr(a), Value::Ptr(b)) => a == b,
            (Value::Vector(a), Value::Vector(b)) => a == b,
            (Value::Text(a), Value::Text(b)) => a == b,
            (Value::Void, Value::Void) => true,
            // a missing thing equals nothing but nothing
            (Value::Ptr(None), Value::Int(0)) | (Value::Int(0), Value::Ptr(None)) => true,
            _ => false,
        }
    }

    /// A value of a DSG variable read from the level.
    pub fn from_dsg(ty: DsgType, v: &DsgValue, texts: &[Arc<str>]) -> Value {
        match (ty, v) {
            (DsgType::Boolean, DsgValue::Bool(b)) => Value::Bool(*b),
            (_, DsgValue::Bool(b)) => Value::Bool(*b),
            (DsgType::Float, DsgValue::Float(f)) => Value::Float(*f),
            (_, DsgValue::Int(i)) => Value::Int(*i as i32),
            (_, DsgValue::Float(f)) => Value::Float(*f),
            (_, DsgValue::Vector(v)) => Value::Vector(Vec3::from(*v)),
            (_, DsgValue::Pointer(p)) => Value::Ptr(*p),
            (DsgType::Text, DsgValue::Raw(r)) => texts.get(*r as usize).map_or_else(|| Value::text(""), |t| Value::Text(t.clone())),
            (_, DsgValue::Raw(r)) => Value::Int(*r as i32),
            (_, DsgValue::Array(items)) => {
                let element = ty.element().unwrap_or(ty);
                Value::Array(items.iter().map(|i| Value::from_dsg(element, i, texts)).collect())
            }
            (_, DsgValue::List { .. }) => Value::Array(Vec::new()),
        }
    }

    /// What a variable of this type holds when this is stored in it: whole
    /// numbers wrap to their size, reals and booleans convert.
    pub fn narrowed(self, ty: DsgType) -> Value {
        use DsgType::*;
        match ty {
            Boolean => Value::Bool(self.truthy()),
            Byte => Value::Int(self.int() as i8 as i32),
            UByte => Value::Int(self.int() as u8 as i32),
            Short => Value::Int(self.int() as i16 as i32),
            UShort => Value::Int(self.int() as u16 as i32),
            Int | UInt | Caps | SoundEvent => Value::Int(self.int()),
            Float => Value::Float(self.float()),
            Vector => match self {
                Value::Vector(_) => self,
                _ => Value::Vector(Vec3::ZERO),
            },
            _ => self,
        }
    }
}

/// Arithmetic of scripts: integers stay integers, a real anywhere makes a real.
pub fn arithmetic(op: char, a: &Value, b: &Value) -> Value {
    match (op, a, b) {
        ('+', Value::Vector(x), Value::Vector(y)) => return Value::Vector(*x + *y),
        ('-', Value::Vector(x), Value::Vector(y)) => return Value::Vector(*x - *y),
        (_, Value::Vector(_), Value::Vector(_)) => return Value::Void,
        ('*', Value::Vector(x), s) | ('*', s, Value::Vector(x)) => return Value::Vector(*x * s.float()),
        ('/', Value::Vector(x), s) => {
            let d = s.float();
            return Value::Vector(if d == 0.0 { Vec3::ZERO } else { *x / d });
        }
        _ => {}
    }
    let whole = |v: &Value| matches!(v, Value::Int(_) | Value::Bool(_));
    if whole(a) && whole(b) {
        let (x, y) = (a.int(), b.int());
        return Value::Int(match op {
            '+' => x.wrapping_add(y),
            '-' => x.wrapping_sub(y),
            '*' => x.wrapping_mul(y),
            '/' => x.checked_div(y).unwrap_or(0),
            '%' => x.checked_rem(y).unwrap_or(0),
            _ => 0,
        });
    }
    let (x, y) = (a.float(), b.float());
    Value::Float(match op {
        '+' => x + y,
        '-' => x - y,
        '*' => x * y,
        '/' => {
            if y == 0.0 {
                0.0
            } else {
                x / y
            }
        }
        '%' => {
            if y == 0.0 {
                0.0
            } else {
                x % y
            }
        }
        _ => 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_stay_integers_and_a_real_makes_a_real() {
        assert_eq!(arithmetic('+', &Value::Int(2), &Value::Int(3)), Value::Int(5));
        assert_eq!(arithmetic('/', &Value::Int(7), &Value::Int(2)), Value::Int(3));
        assert_eq!(arithmetic('*', &Value::Int(2), &Value::Float(1.5)), Value::Float(3.0));
        assert_eq!(arithmetic('/', &Value::Float(1.0), &Value::Int(0)), Value::Float(0.0));
        assert_eq!(arithmetic('/', &Value::Int(1), &Value::Int(0)), Value::Int(0));
    }

    #[test]
    fn numbers_compare_by_value() {
        assert!(Value::Int(1).same(&Value::Float(1.0)));
        assert!(Value::Bool(true).same(&Value::Int(1)));
        assert!(!Value::Ptr(None).same(&Value::Int(1)));
        assert!(Value::NOBODY.same(&Value::NOBODY));
    }

    #[test]
    fn stored_values_take_the_size_of_their_variable() {
        assert_eq!(Value::Int(300).narrowed(DsgType::UByte), Value::Int(44));
        assert_eq!(Value::Int(200).narrowed(DsgType::Byte), Value::Int(-56));
        assert_eq!(Value::Int(3).narrowed(DsgType::Float), Value::Float(3.0));
        assert_eq!(Value::Float(2.9).narrowed(DsgType::Int), Value::Int(2));
        assert_eq!(Value::Int(2).narrowed(DsgType::Boolean), Value::Bool(true));
    }
}

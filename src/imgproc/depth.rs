/*
 *  depth.rs
 *  purecv
 *
 *  This file is part of purecv - WebARKit.
 *
 *  purecv is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  purecv is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 *
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with purecv.  If not, see <http://www.gnu.org/licenses/>.
 *
 *  As a special exception, the copyright holders of this library give you
 *  permission to link this library with independent modules to produce an
 *  executable, regardless of the license terms of these independent modules, and to
 *  copy and distribute the resulting executable under terms of your choice,
 *  provided that you also meet, for each linked independent module, the terms and
 *  conditions of the license of that module. An independent module is a module
 *  which is neither derived from nor based on this library. If you modify this
 *  library, you may extend this exception to your version of the library, but you
 *  are not obligated to do so. If you do not wish to do so, delete this exception
 *  statement from your version.
 *
 *  Copyright 2026 WebARKit.
 *
 *  Author(s): Walter Perdan @kalwalt https://github.com/kalwalt
 *
 */

//! Run-time element-depth dispatch for the generic imgproc functions.
//!
//! The public functions stay generic over `T`; the depths OpenCV accepts are checked at run
//! time with [`depth_of`], which maps `T` to OpenCV's depth (`CV_8U`, `CV_8S`, ...).

use core::any::TypeId;

/// The element depths OpenCV has (`CV_16F` aside). `u32`, `i64` and `u64` have none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Depth {
    /// `CV_8U`
    U8,
    /// `CV_8S`
    I8,
    /// `CV_16U`
    U16,
    /// `CV_16S`
    I16,
    /// `CV_32S`
    I32,
    /// `CV_32F`
    F32,
    /// `CV_64F`
    F64,
}

/// OpenCV's depth of `T`, or `None` for element types OpenCV has no depth for.
pub(crate) fn depth_of<T: 'static>() -> Option<Depth> {
    let id = TypeId::of::<T>();
    if id == TypeId::of::<u8>() {
        Some(Depth::U8)
    } else if id == TypeId::of::<i8>() {
        Some(Depth::I8)
    } else if id == TypeId::of::<u16>() {
        Some(Depth::U16)
    } else if id == TypeId::of::<i16>() {
        Some(Depth::I16)
    } else if id == TypeId::of::<i32>() {
        Some(Depth::I32)
    } else if id == TypeId::of::<f32>() {
        Some(Depth::F32)
    } else if id == TypeId::of::<f64>() {
        Some(Depth::F64)
    } else {
        None
    }
}
